"""Train and score GLiNER models per backbone, for the experiments that compare GLiNER backbones.

The steps an experiment's `train_gliner.py` dispatches to through `run`:

- `smoke`: train each backbone the config's smoke list names briefly, and
  record whether the training loss falls and the model predicts spans.
- `search`: one Optuna study per backbone over its training settings, each
  trial scored on the pooled validation windows of the config's entries.
- `train`: train each backbone at its study's best settings, or at the fixed
  settings its config entry names, once per seed; save the model and its
  predictions on every validation and test split.
- `score-released`: score a public GLiNER model as released.

Validation splits are scored inside the runs; test predictions are saved as
MLflow artifacts and scored only by the experiment's `analysis.py`.

Each run sits on one GPU, so its batch is the same on any machine. With several
GPUs named, `run` starts one worker per GPU by rerunning the calling script:
workers share a study's trials, and split the backbones and seeds of `smoke`
and `train`. Every setting comes from the experiment's config; the experiment's
name, round and data folder come from its `GlinerExperiment`.
"""

import csv
import functools
import gzip
import hashlib
import json
import logging
import os
import random
import re
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slm4ie.data.tasks.config import TaskEntry, TasksConfig, load_tasks_config, resolve_output_dir
from slm4ie.evaluation.gliner_models import (
    GlinerRecord,
    download_pile_ner,
    predict_documents,
    read_gliner_records,
    task_examples_to_gliner,
)
from slm4ie.evaluation.scoring import score_spans
from slm4ie.utils.config import load_yaml
from slm4ie.utils.mlflow import (
    ensure_experiment,
    git_branch,
    git_commit,
    log_artifact,
    log_artifacts,
    log_metrics,
    log_params,
    mlflow_run,
    resolve_tracking_uri,
    set_tags,
)
from slm4ie.utils.versioning import file_sha256

# torch, gliner, optuna and transformers are imported inside the functions:
# run pins CUDA_VISIBLE_DEVICES before anything touches CUDA

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

# the repository's one task registry, which every GLiNER experiment reads its splits from
TASKS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data" / "tasks.yaml"
CONFIG_NAME = Path("configs") / "train-backbone.yaml"
# the date an experiment opened, which its folder name puts before the slug
OPENED_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}-")
# how many of the first and of the last logged losses a smoke run averages
LOSS_WINDOW = 3
PILE_NER = "pile-ner"
PILE_NER_SUK = "pile-ner+suk"
SUK = "suk"
TRAINING_DATA = (PILE_NER, PILE_NER_SUK)
COMMANDS = ("smoke", "sweep", "search", "train", "repredict", "score-released")
# the weights file a local backbone folder holds, which its pinned hash covers
LOCAL_WEIGHTS = "model.safetensors"
# the source a backbone trained at fixed settings names in place of a trial number
FIXED_SETTINGS = "config"
SUK_TRAIN_ENTRY = "ner/suk"
SUK_ADDED_VARIANT = "suk-added"
RELEASED_VARIANT = "gliner-multi-released"
STREAMING_SPAN = "streaming span"
SPLITS = ("val", "test")
POOLED_METRIC = "val_pooled_span_f1"
BYTES_PER_GB = 1024**3
# environment variables a worker reads; run sets them for each GPU
WORKER_INDEX_ENV = "WORKER_INDEX"
WORKER_COUNT_ENV = "WORKER_COUNT"
STORAGE_ENV = "OPTUNA_STORAGE"
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
TRIAL_STATE_TAG = "trial_state"
TRIAL_COMPLETE, TRIAL_PRUNED, TRIAL_FAILED = "COMPLETE", "PRUNED", "FAILED"
# the sentence a warm-up inference reads before timing starts
WARM_UP_TEXT = "Ana živi v Ljubljani."

# ===============================
# Helpers
# ===============================


@dataclass(frozen=True)
class GlinerExperiment:
    """The experiment a GLiNER run belongs to: its name, round, config and data folder.

    Attributes:
        slug: The experiment's slug, the name of its folder without the opening date.
        folder: The experiment's folder under `experiments/`.
        repo_root: The repository that holds the `experiments/` folder and the `data/` link.
        round: The record's open round, tagged on every run.
    """

    slug: str
    folder: Path
    repo_root: Path
    round: str = "R1"

    @classmethod
    def from_script(cls, script: str | Path, round: str = "R1") -> "GlinerExperiment":
        """Name the experiment after the folder that holds its script, `<date opened>-<slug>` or `<slug>`.

        Args:
            script: Path of the experiment's `train_gliner.py`.
            round: The record's open round.

        Returns:
            The experiment.

        Raises:
            ValueError: If the script sits in no `experiments/` folder.
        """
        folder = Path(script).resolve().parent
        experiments = next((parent for parent in folder.parents if parent.name == "experiments"), None)
        if experiments is None:
            raise ValueError(f"script {script} sits in no experiments/ folder")
        slug = OPENED_PREFIX.sub("", folder.name)
        return cls(slug=slug, folder=folder, repo_root=experiments.parent, round=round)

    @property
    def mlflow_experiment(self) -> str:
        """The MLflow experiment its runs log to, `slm4ie/<slug>`."""
        return f"slm4ie/{self.slug}"

    @property
    def config_path(self) -> Path:
        """The experiment's training config, `configs/train-backbone.yaml` in its folder."""
        return self.folder / CONFIG_NAME

    @property
    def data_dir(self) -> Path:
        """The experiment's data folder, `data/experiments/<slug>/` from the repository root."""
        return self.repo_root / "data" / "experiments" / self.slug


class SkippedBatches(logging.Handler):
    """Count the batches GLiNER's trainer skips after running out of GPU memory.

    The trainer logs a warning and returns a zero loss for such a batch, so a
    run that skips one would train on less data without failing.
    """

    def __init__(self) -> None:
        """Start the count at zero."""
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Count a record that reports a skipped batch.

        Args:
            record: A log record of GLiNER's trainer.
        """
        if "Skipping batch" in record.getMessage():
            self.count += 1


def worker_share(items: list[Any], worker: tuple[int, int]) -> list[Any]:
    """Keep this worker's share of a list, when several workers split it.

    Args:
        items: The items every worker sees.
        worker: This worker's index and the worker count.

    Returns:
        Every item for a lone worker; otherwise every n-th item from the worker's index.
    """
    index, count = worker
    return items[index::count]


def accumulation_steps(settings: Mapping[str, Any]) -> int:
    """Work out the gradient accumulation that makes up the global batch on one GPU.

    Args:
        settings: The config's `training` block.

    Returns:
        Batches accumulated before an optimizer step.

    Raises:
        ValueError: If the global batch is not a multiple of the device batch.
    """
    global_batch, device_batch = int(settings["global_batch_size"]), int(settings["device_batch_size"])
    if global_batch % device_batch:
        raise ValueError(f"global_batch_size={global_batch} is not a multiple of device_batch_size={device_batch}")
    return global_batch // device_batch


def check_config(config: Mapping[str, Any], backbones: list[str]) -> None:
    """Refuse a config or a backbone list the runs cannot use, naming the setting and its value.

    Args:
        config: The experiment config.
        backbones: The backbone keys the command will run.

    Raises:
        KeyError: If a backbone key is not in the config, or a local backbone pins no `sha256`.
        ValueError: If `schedule.eval_every` does not divide `schedule.steps`.
    """
    unknown = [backbone for backbone in backbones if backbone not in config["backbones"]]
    if unknown:
        raise KeyError(f"backbones {unknown} are not in the config; known: {sorted(config['backbones'])}")
    unpinned = [
        key for key in backbones if "local" in config["backbones"][key] and "sha256" not in config["backbones"][key]
    ]
    if unpinned:
        raise KeyError(f"local backbones {unpinned} pin no sha256 of their weights in the config")
    steps, eval_every = int(config["schedule"]["steps"]), int(config["schedule"]["eval_every"])
    if eval_every > steps or steps % eval_every:
        raise ValueError(f"schedule.eval_every={eval_every} does not divide schedule.steps={steps}")
    accumulation_steps(config["training"])


def pile_ner_path(data_dir: Path) -> Path:
    """Locate the Pile-NER download folder of the experiment.

    Args:
        data_dir: The experiment's data folder.

    Returns:
        The folder `data.json` is downloaded into.
    """
    return data_dir / "raw" / "pile-ner"


def load_pile_ner(config: Mapping[str, Any], data_dir: Path) -> list[GlinerRecord]:
    """Download Pile-NER at its pinned revision when absent and read its records.

    Args:
        config: The experiment config.
        data_dir: The experiment's data folder.

    Returns:
        The Pile-NER training records.
    """
    source = config["pile_ner"]
    path = download_pile_ner(source["repo_id"], source["revision"], pile_ner_path(data_dir))
    training_set = read_gliner_records(path)
    logger.info("pile_ner records=%d dropped_spans=%d", len(training_set.records), training_set.dropped_spans)
    return training_set.records


@functools.cache
def tasks_config() -> TasksConfig:
    """Read the task registry once per process.

    Returns:
        The parsed task registry.
    """
    return load_tasks_config(TASKS_CONFIG)


def task_entry(entry_key: str) -> TaskEntry:
    """Find one entry of the task registry.

    Args:
        entry_key: Entry key such as `ner/suk`.

    Returns:
        The entry.

    Raises:
        KeyError: If the registry has no such entry.
    """
    entries = {entry.key: entry for entry in tasks_config().entries}
    if entry_key not in entries:
        raise KeyError(f"task registry {TASKS_CONFIG} has no entry {entry_key!r}; known: {sorted(entries)}")
    return entries[entry_key]


def load_split(entry_key: str, split: str) -> list[dict[str, Any]]:
    """Read one split of a task registry entry.

    Args:
        entry_key: Entry key such as `ner/suk`.
        split: `train`, `val` or `test`.

    Returns:
        The split's examples in file order.

    Raises:
        FileNotFoundError: If the split was not built.
    """
    entry = task_entry(entry_key)
    path = resolve_output_dir(entry, tasks_config().roots) / entry.splits[split]
    if not path.is_file():
        raise FileNotFoundError(f"split {path} is missing; build it with `prepare_datasets.py tasks {entry_key}`")
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def entry_label_strings(config: Mapping[str, Any], entry_key: str | list[str]) -> dict[str, str]:
    """Map each label of a registry entry to its fixed prompt string.

    Args:
        config: The experiment config.
        entry_key: Registry key or explicit list of tags in prompt order.

    Returns:
        The entry's tags, each with its prompt string.

    Raises:
        KeyError: If a tag of the entry has no prompt string in the config.
    """
    tags = entry_key if isinstance(entry_key, list) else task_entry(entry_key).labels or []
    missing = [tag for tag in tags if tag not in config["label_strings"]]
    if missing:
        raise KeyError(f"tags {missing} of {entry_key!r} have no prompt string in the config's label_strings")
    return {tag: config["label_strings"][tag] for tag in tags}


def training_records(config: Mapping[str, Any], data_dir: Path, training_data: str) -> list[GlinerRecord]:
    """Assemble English, mixed, or Slovene-only training records.

    Args:
        config: The experiment config.
        data_dir: The experiment's data folder.
        training_data: `pile-ner`, `pile-ner+suk` or `suk`.

    Returns:
        The training records.
    """
    records = [] if training_data == SUK else load_pile_ner(config, data_dir)
    if training_data in (PILE_NER_SUK, SUK):
        labels = entry_label_strings(config, SUK_TRAIN_ENTRY)
        conversion = task_examples_to_gliner(load_split(SUK_TRAIN_ENTRY, "train"), labels, config["window_chars"])
        logger.info("suk records=%d refused_spans=%d", len(conversion.records), conversion.refused_spans)
        records = records + conversion.records
        if training_data == SUK and len(records) != config.get("expected_records", len(records)):
            raise ValueError(f"unexpected SUK window count: {len(records)}")
    return records


def prepare_backbone(config: Mapping[str, Any], backbone: str, data_dir: Path) -> str:
    """Return the backbone's model id, or a local folder GLiNER can load.

    A backbone whose config names `local: <folder>` is a checkpoint folder under
    the experiment's data folder, such as a model the project pretrained; its
    weights must match the `sha256` the entry pins. A backbone whose config names
    `copy: text-decoder` is saved as its text-only
    causal decoder, for a vision-language checkpoint such as Qwen3.5. One that
    names `copy: fast-tokenizer` is saved with its `tokenizer.json` loaded as a
    plain fast tokenizer, for SloBERTa, whose mapped tokenizer class fails to
    build under transformers 5. A copy is built in a temporary folder and moved
    into place whole, so a failed save leaves nothing to reuse.

    Args:
        config: The experiment config.
        backbone: Key of the backbone in the config.
        data_dir: The experiment's data folder.

    Returns:
        A model id or a local folder for `model_name` in the GLiNER config.

    Raises:
        FileNotFoundError: If a local backbone's weights are missing.
        ValueError: If a local backbone's weights differ from its pinned hash, or the backbone names an
            unknown copy kind.
    """
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    spec = config["backbones"][backbone]

    # a local checkpoint is used in place, once its weights match the pinned hash
    if "local" in spec:
        folder = data_dir / spec["local"]
        weights = folder / LOCAL_WEIGHTS
        if not weights.is_file():
            raise FileNotFoundError(f"backbone {backbone!r} has no weights at {weights}")
        digest = file_sha256(weights)
        if digest != spec["sha256"]:
            raise ValueError(f"backbone {backbone!r} weights at {weights} have sha256 {digest}, not {spec['sha256']}")
        return str(folder)

    kind = spec.get("copy")
    if kind is None:
        return spec["model"]
    path = data_dir / "interim" / "backbones" / backbone
    if path.is_dir():
        return str(path)
    if kind not in {"text-decoder", "fast-tokenizer"}:
        raise ValueError(f"backbone {backbone!r} names unknown copy kind {kind!r}")

    # save the copy GLiNER's loaders can read, then move it into place
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f"{backbone}-", dir=path.parent))
    if kind == "text-decoder":
        AutoTokenizer.from_pretrained(spec["model"]).save_pretrained(partial)
        AutoModelForCausalLM.from_pretrained(spec["model"]).save_pretrained(partial)
    else:
        PreTrainedTokenizerFast.from_pretrained(spec["model"]).save_pretrained(partial)
        AutoModel.from_pretrained(spec["model"]).save_pretrained(partial)
    partial.rename(path)
    logger.info("backbone=%s copy=%s saved to %s", backbone, kind, path)
    return str(path)


def check_smoke(config: Mapping[str, Any], backbones: list[str], data_dir: Path) -> None:
    """Refuse a decoder, or a backbone the config's smoke list names, that has not passed its smoke test here.

    Args:
        config: The experiment config.
        backbones: The backbone keys the command will run.
        data_dir: The experiment's data folder, which holds `interim/smoke/<backbone>.json`.

    Raises:
        ValueError: If such a backbone's smoke result is missing or failed.
    """
    slovene = config.get("training_data") == SUK
    for backbone in config["smoke"]["backbones"] if slovene else backbones:
        is_decoder = config["backbones"][backbone]["architecture"] == STREAMING_SPAN
        if not is_decoder and backbone not in config["smoke"]["backbones"]:
            continue
        variant = f"{backbone}-suk" if slovene else backbone
        path = data_dir / "interim" / "smoke" / f"{variant}.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not result.get("passed"):
            raise ValueError(f"backbone {backbone!r} has no passed smoke test at {path}; run `smoke` first")


def build_model(config: Mapping[str, Any], backbone: str, data_dir: Path, seed: int) -> Any:
    """Build an untrained GLiNER model of the backbone's architecture on its pretrained weights.

    Args:
        config: The experiment config.
        backbone: Key of the backbone in the config.
        data_dir: The experiment's data folder, which holds local backbone copies.
        seed: Seed of the head's initial weights.

    Returns:
        The GLiNER model, in float32 on the CPU.
    """
    import torch
    from gliner import GLiNER
    from transformers import set_seed

    spec = config["backbones"][backbone]
    model_name = prepare_backbone(config, backbone, data_dir)
    model_config = {**config["architectures"][spec["architecture"]], "model_name": model_name}
    set_seed(seed)
    return GLiNER.from_config(model_config).to(dtype=torch.float32)


def make_skip_guard(skipped: SkippedBatches) -> Any:
    """Build a trainer callback that stops training at the first skipped batch.

    Args:
        skipped: The handler counting the trainer's skipped batches.

    Returns:
        The callback.
    """
    from transformers import TrainerCallback

    class SkipGuard(TrainerCallback):
        """Raise as soon as the trainer has skipped a batch for lack of GPU memory."""

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            """Raise when the count of skipped batches is above zero."""
            if skipped.count:
                raise RuntimeError(
                    f"the trainer skipped {skipped.count} batches by step {state.global_step} for lack of GPU memory"
                )

    return SkipGuard()


def train_model(
    model: Any,
    records: list[GlinerRecord],
    settings: Mapping[str, Any],
    steps: int,
    seed: int,
    log_every: int,
    callbacks: list[Any] | None = None,
) -> list[dict[str, float]]:
    """Train a GLiNER model on one GPU for a number of steps and return the trainer's log history.

    The trainer is built as GLiNER's own `train_model` builds it, so callbacks can
    join it. A skipped batch stops training at the step it happened.

    Args:
        model: The GLiNER model.
        records: Training records.
        settings: The config's `training` block, with a trial's settings merged over it.
        steps: Optimizer steps to train.
        seed: Seed of the trainer's shuffling.
        log_every: Steps between two logged losses.
        callbacks: Further trainer callbacks, such as the validation scorer of a trial.

    Returns:
        The trainer's log history, one dict per logging step.

    Raises:
        RuntimeError: If more than one GPU is visible, or the trainer skipped a batch.
    """
    import torch
    from gliner.training import Trainer

    if torch.cuda.device_count() > 1:
        raise RuntimeError(f"{torch.cuda.device_count()} GPUs are visible; a run sits on one, name it in gpus")

    # count skipped batches and stop at the first
    skipped = SkippedBatches()
    trainer_logger = logging.getLogger("gliner.training.trainer")
    trainer_logger.addHandler(skipped)

    with tempfile.TemporaryDirectory() as output_dir:
        args = model.create_training_args(
            output_dir=output_dir,
            max_steps=steps,
            lr_scheduler_type=settings["scheduler"],
            warmup_steps=float(settings["warmup_ratio"]),  # a value below 1 is a share of the steps
            warmup_ratio=0.0,  # GLiNER falls back to its 10% default when warmup_steps is 0
            per_device_train_batch_size=int(settings["device_batch_size"]),
            gradient_accumulation_steps=accumulation_steps(settings),
            optim=settings["optimizer"],
            learning_rate=float(settings["lr_encoder"]),
            others_lr=float(settings["lr_others"]),
            weight_decay=float(settings["weight_decay_encoder"]),
            others_weight_decay=float(settings["weight_decay_other"]),
            max_grad_norm=float(settings["max_grad_norm"]),
            focal_loss_alpha=float(settings["focal_loss_alpha"]),
            focal_loss_gamma=float(settings["focal_loss_gamma"]),
            loss_reduction=settings["loss_reduction"],
            negatives=float(settings["negatives"]),
            bf16=bool(settings["bf16"]),
            seed=seed,
            logging_steps=log_every,
            save_strategy="no",
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=records,
            eval_dataset=None,
            data_collator=model._create_data_collator(),  # the collator GLiNER's own train_model builds
            processing_class=model.data_processor.transformer_tokenizer,
            callbacks=[make_skip_guard(skipped), *(callbacks or [])],
        )
        try:
            trainer.train()
        finally:
            trainer_logger.removeHandler(skipped)

    return list(trainer.state.log_history)


def log_losses(history: list[dict[str, float]]) -> None:
    """Log the training losses of a trainer's history to the active MLflow run, step by step.

    Args:
        history: The trainer's log history.
    """
    for entry in history:
        if "loss" in entry and "step" in entry:
            log_metrics({"train_loss": float(entry["loss"])}, step=int(entry["step"]))


def predict_entry(
    model: Any, config: Mapping[str, Any], entry: str, examples: list[dict[str, Any]], threshold: float
) -> Any:
    """Predict the documents of one entry's split with the entry's label strings.

    An entry the config's `prompt_labels` maps to another entry is prompted with that entry's label strings
    instead, in its order.

    Args:
        model: The GLiNER model, on its GPU.
        config: The experiment config.
        entry: Entry key such as `ner/suk`.
        examples: The split's examples.
        threshold: Lowest span score kept.

    Returns:
        The `GlinerPredictions` of the documents.
    """
    settings = config["evaluation"]
    return predict_documents(
        model,
        examples,
        entry_label_strings(config, config.get("prompt_labels", {}).get(entry, entry)),
        threshold=threshold,
        batch_size=settings["batch_size"],
        max_chars=config["window_chars"],
    )


def spans_above(spans: list[list[dict[str, Any]]], threshold: float) -> list[list[dict[str, Any]]]:
    """Keep each document's spans scored over a threshold.

    GLiNER keeps the higher-scored of two overlapping spans, so predicting at a
    floor and keeping the spans over a threshold gives the spans it predicts at
    that threshold.

    Args:
        spans: One list of scored spans per document.
        threshold: The threshold; GLiNER keeps a span scored strictly over it.

    Returns:
        One list of spans per document.
    """
    return [[span for span in document if span["score"] > threshold] for document in spans]


def pooled_validation(config: Mapping[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Read the validation splits that are pooled for the pick and the tuning.

    Args:
        config: The experiment config.

    Returns:
        Each pooled entry key with its validation examples.
    """
    return [(entry, load_split(entry, "val")) for entry in config["evaluation"]["pooled"]]


def score_pooled(model: Any, config: Mapping[str, Any], validation: list[tuple[str, list[dict[str, Any]]]]) -> float:
    """Score micro strict span F1 over the pooled validation documents.

    Args:
        model: The GLiNER model, on its GPU.
        config: The experiment config.
        validation: The pooled entries with their validation examples.

    Returns:
        Strict span F1 over every pooled document.
    """
    examples, spans = [], []
    for entry, split in validation:
        examples += split
        spans += predict_entry(model, config, entry, split, config["evaluation"]["threshold"]).spans
    return score_spans(examples, spans)["span_f1"]


def sweep_score(
    model: Any, config: Mapping[str, Any], validation: list[tuple[str, list[dict[str, Any]]]]
) -> tuple[float, float]:
    """Return the lowest best threshold and pooled validation strict span F1."""
    # predict once at the floor
    floor = config["prediction_floor"]
    examples, spans = [], []
    for entry, split in validation:
        examples.extend(split)
        spans.extend(predict_entry(model, config, entry, split, floor).spans)

    # match the analysis grid and keep the first maximum
    grid = [percent / 100 for percent in range(5, 100, 5) if percent / 100 >= floor]
    scores = [(threshold, score_spans(examples, spans_above(spans, threshold))["span_f1"]) for threshold in grid]
    return max(scores, key=lambda pair: pair[1])


def make_validation_callback(
    config: Mapping[str, Any],
    validation: list[tuple[str, list[dict[str, Any]]]],
    on_score: Callable[[int, float], None],
) -> Any:
    """Build a trainer callback that scores the pooled validation every `eval_every` steps.

    Args:
        config: The experiment config.
        validation: The pooled entries with their validation examples.
        on_score: Called with the step and the score; it may raise to stop training.

    Returns:
        The callback.
    """
    from transformers import TrainerCallback

    eval_every = int(config["schedule"]["eval_every"])

    class ValidationCallback(TrainerCallback):
        """Score the pooled validation at fixed steps and hand the score on."""

        def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
            """Score at every `eval_every`-th optimizer step, then return the model to training."""
            if state.global_step % eval_every:
                return
            model.eval()
            score = score_pooled(model, config, validation)
            model.train()
            on_score(state.global_step, score)

    return ValidationCallback()


def predict_entries(
    model: Any,
    config: Mapping[str, Any],
    out_dir: Path,
    *,
    entries: list[str] | None = None,
    splits: list[str] | None = None,
) -> dict[str, float]:
    """Save predictions for the requested splits and score validation only.

    The predictions are saved with their scores down to the config's `prediction_floor`, when it names one,
    so a threshold can be picked on validation later; the metrics are scored at the config's threshold.

    Args:
        model: The GLiNER model, on its GPU.
        config: The experiment config.
        out_dir: Folder that receives `<split>-<dataset>.jsonl.gz`, one line per document.
        entries: Registry keys to predict, defaulting to all configured entries.
        splits: Splits to predict, defaulting to validation and test.

    Returns:
        Validation strict, relaxed and partial-overlap span F1 per entry and pooled,
        window counts, peak GPU memory in GB with the weights, and documents per
        second of inference over every split.
    """
    import torch

    settings = config["evaluation"]
    floor = config.get("prediction_floor", settings["threshold"])
    metrics: dict[str, float] = {}
    pooled_examples, pooled_spans = [], []
    documents, seconds = 0, 0.0

    # clear what training left, warm the model up, then start the memory peak
    free_gpu()
    model.inference([WARM_UP_TEXT], [config["label_strings"]["PER"]], threshold=floor)
    torch.cuda.reset_peak_memory_stats()

    for entry in settings["entries"] if entries is None else entries:
        dataset = task_entry(entry).dataset
        for split in SPLITS if splits is None else splits:
            examples = load_split(entry, split)
            predictions = predict_entry(model, config, entry, examples, floor)

            # save one line per document
            with gzip.open(out_dir / f"{split}-{dataset}.jsonl.gz", "wt", encoding="utf-8") as lines:
                for example, spans in zip(examples, predictions.spans, strict=True):
                    lines.write(json.dumps({"id": example["id"], "spans": spans}, ensure_ascii=False) + "\n")
            metrics[f"{split}_{dataset}_windows"] = predictions.windows
            metrics[f"{split}_{dataset}_truncated_windows"] = predictions.truncated_windows
            documents += len(examples)
            seconds += predictions.inference_seconds

            # score validation only; test waits for the pick
            if split == "val":
                spans = spans_above(predictions.spans, settings["threshold"])
                scores = score_spans(examples, spans)
                for kind in ("span_f1", "span_relaxed_f1", "span_partial_f1"):
                    metrics[f"val_{dataset}_{kind}"] = scores[kind]
                if entry in settings["pooled"]:
                    pooled_examples += examples
                    pooled_spans += spans

    if pooled_examples:
        pooled = score_spans(pooled_examples, pooled_spans)
        metrics[POOLED_METRIC] = pooled["span_f1"]
        metrics["val_pooled_span_relaxed_f1"] = pooled["span_relaxed_f1"]
        metrics["val_pooled_span_partial_f1"] = pooled["span_partial_f1"]
    metrics["peak_inference_memory_gb"] = torch.cuda.max_memory_allocated() / BYTES_PER_GB
    metrics["documents_per_second"] = documents / seconds
    return metrics


def tuned_settings(config: Mapping[str, Any], backbone: str, params: Mapping[str, float]) -> dict[str, Any]:
    """Merge the backbone's device batch and a trial's settings over the shared training settings.

    Args:
        config: The experiment config.
        backbone: Key of the backbone; its config entry may set a smaller `device_batch_size`.
        params: The trial's settings, named as in the search space.

    Returns:
        The training settings; one weight decay serves the backbone and the head.
    """
    device = {key: value for key, value in config["backbones"][backbone].items() if key == "device_batch_size"}
    tuned = {key: value for key, value in params.items() if key != "weight_decay"}
    settings = {**config["training"], **device, **tuned}
    if "weight_decay" in params:
        settings["weight_decay_encoder"] = settings["weight_decay_other"] = params["weight_decay"]
    return settings


def study_storage() -> Any:
    """Open the Optuna storage `OPTUNA_STORAGE` names: a database URL, or a journal file for parallel workers.

    Returns:
        The storage, or its URL.

    Raises:
        KeyError: If `OPTUNA_STORAGE` is unset.
    """
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    if STORAGE_ENV not in os.environ:
        raise KeyError(f"{STORAGE_ENV} is unset; set it to a database URL or a journal file path")
    storage = os.environ[STORAGE_ENV]
    return storage if "://" in storage else JournalStorage(JournalFileBackend(storage))


def study_name(experiment: GlinerExperiment, config: Mapping[str, Any], backbone: str, tier: str) -> str:
    """Name the Optuna study of one backbone, so a changed config or another tier starts a new one.

    Args:
        experiment: The experiment the study belongs to.
        config: The experiment config.
        backbone: Key of the backbone in the config.
        tier: The run tier tag.

    Returns:
        `<slug>-<backbone>-<tier>-<hash>`, the hash over everything a trial's score depends on.
    """
    keys = ("backbones", "architectures", "training", "schedule", "search", "window_chars", "evaluation", "pile_ner")
    settings = {key: config[key] for key in keys}
    settings["backbones"] = config["backbones"][backbone]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    return f"{experiment.slug}-{backbone}-{tier}-{digest}"


def backbone_settings(
    experiment: GlinerExperiment, config: Mapping[str, Any], backbone: str, tier: str
) -> tuple[dict[str, float], int | str]:
    """Find the settings a backbone trains at: fixed in its config entry, or its study's best trial.

    A backbone whose entry names `settings` trains at them, so a backbone tuned in
    an earlier experiment is retrained as it was, and no study is opened.

    Args:
        experiment: The experiment the backbone's study belongs to.
        config: The experiment config.
        backbone: Key of the backbone in the config.
        tier: The run tier tag; a run trains from the study of the same tier.

    Returns:
        The settings, named as in the search space, and their source: the best trial's number, or `config`
        for fixed settings.

    Raises:
        ValueError: If the backbone's study holds no completed trial.
    """
    import optuna

    fixed = config["backbones"][backbone].get("settings")
    if fixed is not None:
        return dict(fixed), FIXED_SETTINGS
    study = optuna.load_study(study_name=study_name(experiment, config, backbone, tier), storage=study_storage())
    if not any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        raise ValueError(f"study {study.study_name!r} holds no completed trial to train {backbone!r} from")
    return dict(study.best_trial.params), study.best_trial.number


def run_tags(experiment: GlinerExperiment, variant: str, kind: str, tier: str) -> dict[str, str]:
    """Build the tags every run of the experiment carries.

    Args:
        experiment: The experiment the run belongs to.
        variant: The run's variant, a name declared in `variants.yaml`.
        kind: The run's type tag, such as `tuning` or `baseline`.
        tier: `scratch` for a test run, `tracked` for a run a conclusion cites.

    Returns:
        The tags.
    """
    return {
        "tier": tier,
        "type": kind,
        "variant": variant,
        "round": experiment.round,
        "branch": git_branch() or "",
        "base_commit": git_commit() or "",
        "language": "sl",
        "host": socket.gethostname(),
        "gpus": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }


def finished_run_names(experiment: GlinerExperiment, tier: str) -> set[str]:
    """List the names of the experiment's finished runs of one tier.

    Args:
        experiment: The experiment whose runs are listed.
        tier: The run tier tag.

    Returns:
        The run names; empty when the experiment does not exist yet.
    """
    import mlflow

    client = mlflow.MlflowClient(resolve_tracking_uri(None))
    stored = client.get_experiment_by_name(experiment.mlflow_experiment)
    if stored is None:
        return set()
    runs = client.search_runs(
        [stored.experiment_id],
        filter_string=f"tags.tier = '{tier}' and attributes.status = 'FINISHED'",
        max_results=10_000,
    )
    return {run.info.run_name for run in runs if run.info.run_name is not None}


def log_run_inputs(
    config: Mapping[str, Any], config_path: Path, params: Mapping[str, Any], settings: Mapping[str, Any] | None
) -> None:
    """Log a run's settings as params and the whole resolved config as an artifact.

    Args:
        config: The experiment config.
        config_path: Where the config was read from.
        params: The run's own settings, such as the backbone and the seed.
        settings: The training settings the run trains with, from `tuned_settings`; none for a run that trains nothing.
    """
    log_params(
        {
            **params,
            **{f"training.{key}": value for key, value in (settings or {}).items()},
            "window_chars": config["window_chars"],
            "threshold": config["evaluation"]["threshold"],
            "prediction_floor": config.get("prediction_floor", config["evaluation"]["threshold"]),
            **({"pile_ner_revision": config["pile_ner"]["revision"]} if "pile_ner" in config else {}),
            "config_path": str(config_path),
        }
    )
    with tempfile.TemporaryDirectory() as folder:
        resolved = Path(folder) / "train-backbone.resolved.json"
        resolved.write_text(json.dumps(config, indent=2), encoding="utf-8")
        log_artifact(resolved)


def free_gpu() -> None:
    """Release the GPU memory a finished run left cached."""
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


# ===============================
# Steps
# ===============================


def smoke(
    experiment: GlinerExperiment,
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
    tier: str,
) -> None:
    """Train each backbone briefly and record whether its loss falls and it predicts spans.

    Writes one result per backbone to `interim/smoke/<backbone>.json`: parameter
    count, first and last losses, spans predicted on held-out records, and whether
    it passed. A backbone that fails, the library cannot build, or runs out of
    memory is recorded as failed, with its error, and the next one runs.

    Args:
        experiment: The experiment the runs belong to.
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder.
        backbones: This worker's backbone keys.
        tier: The run tier tag.
    """
    settings = config["smoke"]
    training_data = config.get("training_data", PILE_NER)
    records = training_records(config, data_dir, training_data)

    # draw a training slice and a disjoint probe slice
    rng = random.Random(settings["seed"])
    drawn = rng.sample(records, settings["records"] + settings["probe_records"])
    train, probe = drawn[: settings["records"]], drawn[settings["records"] :]

    ensure_experiment(experiment.mlflow_experiment)
    for backbone in backbones:
        variant = f"{backbone}-suk" if training_data == SUK else backbone
        params = {**config["head"], "lr_encoder": settings["lr_encoder"]} if training_data == SUK else {}
        training = tuned_settings(config, backbone, params)
        with mlflow_run(f"smoke-{variant}", tags=run_tags(experiment, variant, "smoke", tier)):
            log_run_inputs(
                config,
                config_path,
                {"backbone": config["backbones"][backbone]["model"], "training_data": training_data, **settings},
                training,
            )
            result: dict[str, Any] = {"backbone": backbone}
            model = None
            try:
                # build and train the model
                model = build_model(config, backbone, data_dir, settings["seed"])
                result["parameters"] = sum(parameter.numel() for parameter in model.parameters())
                history = train_model(
                    model,
                    train,
                    training,
                    settings["steps"],
                    settings["seed"],
                    settings["log_every"],
                )
                log_losses(history)
                losses = [entry["loss"] for entry in history if "loss" in entry]
                result["first_loss"] = sum(losses[:LOSS_WINDOW]) / LOSS_WINDOW
                result["last_loss"] = sum(losses[-LOSS_WINDOW:]) / LOSS_WINDOW

                # predict on the probe records with their own labels
                model = model.to("cuda").eval()
                result["predicted_spans"] = sum(
                    len(model.inference([" ".join(record["tokenized_text"])], sorted({s[2] for s in record["ner"]}))[0])
                    for record in probe
                    if record["ner"]
                )
                result["passed"] = result["last_loss"] < result["first_loss"] and result["predicted_spans"] > 0
            except Exception as error:  # noqa: BLE001 - any failure of a backbone fails its smoke test
                logger.exception("backbone=%s smoke test failed", backbone)
                result["error"] = f"{type(error).__name__}: {error}"
                result["passed"] = False
                set_tags({"error": result["error"][:250]})

            log_metrics({key: float(value) for key, value in result.items() if key not in {"backbone", "error"}})
            out = data_dir / "interim" / "smoke" / f"{variant}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2), encoding="utf-8")
            logger.info("smoke %s", json.dumps(result))
            model = None
            free_gpu()
            if training_data == SUK and not result["passed"]:
                raise RuntimeError(f"{variant} failed the smoke test")


def run_trial(
    trial: Any,
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbone: str,
    records: list[GlinerRecord],
    validation: list[tuple[str, list[dict[str, Any]]]],
    tags: dict[str, str],
) -> float:
    """Train one trial's settings and return its pooled validation F1 at the last step.

    The trial is stopped when its score falls below the median of the completed
    trials at the same step; the final step is never stopped. A stopped trial
    closes its MLflow run as finished, tagged `trial_state=PRUNED`.

    Args:
        trial: The Optuna trial.
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder.
        backbone: Key of the backbone in the config.
        records: Training records.
        validation: The pooled entries with their validation examples.
        tags: The run tags.

    Returns:
        The pooled validation strict span F1 at the last step.

    Raises:
        optuna.TrialPruned: If the pruner stops the trial.
    """
    import optuna

    space, schedule = config["search"]["space"], config["schedule"]
    params = {key: trial.suggest_float(key, low, high, log=log) for key, (low, high, log) in space.items()}
    scores: dict[int, float] = {}
    pruned_at = None

    # report each validation score so the pruner can stop a weak trial
    def on_score(step: int, score: float) -> None:
        nonlocal pruned_at
        scores[step] = score
        log_metrics({POOLED_METRIC: score}, step=step)
        trial.report(score, step)
        if step < schedule["steps"] and trial.should_prune():
            pruned_at = step
            raise optuna.TrialPruned()

    with mlflow_run(f"trial-{backbone}-{trial.number}", tags={**tags, "trial": str(trial.number)}):
        log_run_inputs(
            config,
            config_path,
            {"backbone": config["backbones"][backbone]["model"], **params, **schedule},
            tuned_settings(config, backbone, params),
        )
        model = build_model(config, backbone, data_dir, config["search"]["seed"])
        callback = make_validation_callback(config, validation, on_score)
        try:
            history = train_model(
                model,
                records,
                tuned_settings(config, backbone, params),
                schedule["steps"],
                config["search"]["seed"],
                schedule["log_every"],
                [callback],
            )
            log_losses(history)
            set_tags({TRIAL_STATE_TAG: TRIAL_COMPLETE})
        except optuna.TrialPruned:
            set_tags({TRIAL_STATE_TAG: TRIAL_PRUNED})
            log_metrics({"pruned_at_step": float(pruned_at or 0)})
        except Exception:
            set_tags({TRIAL_STATE_TAG: TRIAL_FAILED})
            raise
        finally:
            model = None
            free_gpu()

    # raise the prune only now, so the MLflow run above closed as finished
    if pruned_at is not None:
        raise optuna.TrialPruned()
    return scores[schedule["steps"]]


def search(
    experiment: GlinerExperiment,
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
    tier: str,
    worker: tuple[int, int],
) -> None:
    """Run one Optuna study per backbone over its training settings.

    The study stops once `trials` trials have completed or been stopped; parallel
    workers share it, and may finish one trial more between them.

    Args:
        experiment: The experiment the studies and runs belong to.
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder.
        backbones: Backbone keys to tune.
        tier: The run tier tag.
        worker: This worker's index and the worker count.
    """
    import optuna
    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState

    finished = (TrialState.COMPLETE, TrialState.PRUNED)
    records = training_records(config, data_dir, PILE_NER)
    validation = pooled_validation(config)
    ensure_experiment(experiment.mlflow_experiment)

    for backbone in backbones:
        name = study_name(experiment, config, backbone, tier)
        storage = study_storage()
        try:
            stored = len(optuna.load_study(study_name=name, storage=storage).trials)
        except KeyError:
            stored = 0
        study = optuna.create_study(
            study_name=name,
            storage=storage,
            direction="maximize",
            load_if_exists=True,
            # seeded past the stored trials, so a resumed study draws new settings
            sampler=optuna.samplers.TPESampler(
                seed=config["search"]["sampler_seed"] + stored + worker[0],
                n_startup_trials=config["search"]["startup_trials"],
            ),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=config["search"]["startup_trials"], n_warmup_steps=config["schedule"]["eval_every"]
            ),
        )
        done = sum(trial.state in finished for trial in study.trials)
        if done >= config["search"]["trials"]:
            logger.info("study=%s already holds %d finished trials", name, done)
            continue

        tags = {**run_tags(experiment, backbone, "tuning", tier), "study": name}
        study.optimize(
            lambda trial, backbone=backbone, tags=tags: run_trial(
                trial, config, config_path, data_dir, backbone, records, validation, tags
            ),
            callbacks=[MaxTrialsCallback(config["search"]["trials"], states=finished)],
        )
        logger.info("study=%s best=%.4f params=%s", name, study.best_value, study.best_params)


def sweep(
    experiment: GlinerExperiment,
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
) -> None:
    """Rank encoder rates for each checkpoint using seed zero and validation data alone.

    Args:
        experiment: The experiment the sweep runs belong to.
        config: The experiment config with the `suk` block merged over it.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder.
        backbones: Backbone keys to sweep.
    """
    # share the training and validation inputs across rates
    records = training_records(config, data_dir, SUK)
    validation = pooled_validation(config)
    schedule = config["schedule"]
    ensure_experiment(experiment.mlflow_experiment)

    # start each rate from the same weights and seed
    for backbone in backbones:
        variant = f"{backbone}-suk"
        scores = []
        for rate in sorted(config["encoder_rates"]):
            tags = {**run_tags(experiment, variant, "tuning", "scratch"), "backbone": backbone, "seed": "0"}
            with mlflow_run(f"sweep-{variant}-{rate:g}", tags=tags):
                settings = tuned_settings(config, backbone, {**config["head"], "lr_encoder": rate})
                params = {"backbone": backbone, "training_data": SUK, "seed": 0, "lr_encoder": rate, **schedule}
                log_run_inputs(config, config_path, params, settings)
                model = build_model(config, backbone, data_dir, 0)
                history = train_model(model, records, settings, schedule["steps"], 0, schedule["log_every"])
                log_losses(history)
                threshold, f1 = sweep_score(model.to("cuda").eval(), config, validation)
                log_metrics({POOLED_METRIC: f1, "picked_threshold": threshold})
                scores.append((rate, threshold, f1))
                logger.info("sweep %s rate=%g threshold=%.2f validation_f1=%.8f", backbone, rate, threshold, f1)
                del model
                free_gpu()

        # prefer the smaller rate on an exact tie
        winner = max(scores, key=lambda row: row[2])
        logger.info("winner %s rate=%g threshold=%.2f validation_f1=%.8f", backbone, *winner)


def train(
    experiment: GlinerExperiment,
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
    seeds: list[int],
    training_data: str,
    tier: str,
    worker: tuple[int, int],
) -> None:
    """Train each backbone at its study's best or its fixed settings once per seed, save the model and predictions.

    A seed whose run of the same tier already finished is skipped, so a larger seed set adds only its new seeds.
    A run with the SUK training split added is tagged with the config's `suk_variant`, a name in which
    `{backbone}` stands for the backbone key, or `suk-added` when the config names none.

    Args:
        experiment: The experiment the runs belong to.
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder; models go to `final/models/<run name>-<tier>/`.
        backbones: Backbone keys to train.
        seeds: Training seeds.
        training_data: `pile-ner`, `pile-ner+suk`, or `suk` (Slovene-only R2 training).
        tier: The run tier tag; a run trains from the study of the same tier.
        worker: This worker's index and the worker count.

    Raises:
        ValueError: If a backbone's study holds no completed trial.
    """
    # find every backbone's settings before training any
    best = {backbone: backbone_settings(experiment, config, backbone, tier) for backbone in backbones}

    schedule = config["schedule"]
    records = training_records(config, data_dir, training_data)
    dataset_params = {}
    if training_data == SUK:
        entry = task_entry(SUK_TRAIN_ENTRY)
        path = resolve_output_dir(entry, tasks_config().roots) / entry.splits["train"]
        dataset_params["suk_train_sha256"] = file_sha256(path)
    suk_variant = config.get("suk_variant", SUK_ADDED_VARIANT)
    ensure_experiment(experiment.mlflow_experiment)

    # name each run, and skip a seed this tier already trained so a larger seed set adds only its new seeds
    planned = []
    for backbone in backbones:
        variant = suk_variant.format(backbone=backbone) if training_data == PILE_NER_SUK else backbone
        if training_data == SUK:
            variant = f"{backbone}-suk"
        for seed in seeds:
            name = f"train-{variant}-seed{seed}" if backbone in variant else f"train-{variant}-{backbone}-seed{seed}"
            planned.append((backbone, seed, variant, name))
    planned = worker_share(planned, worker)
    finished = finished_run_names(experiment, tier)
    for name in sorted(finished & {name for *_, name in planned}):
        logger.info("skip %s: a finished %s run of it exists", name, tier)
    planned = [run for run in planned if run[3] not in finished]

    for backbone, seed, variant, name in planned:
        tags = {**run_tags(experiment, variant, "baseline", tier), "backbone": backbone, "seed": str(seed)}

        with mlflow_run(name, tags=tags):
            params, source = best[backbone]
            log_run_inputs(
                config,
                config_path,
                {
                    "backbone": config["backbones"][backbone]["model"],
                    "training_data": training_data,
                    **dataset_params,
                    "seed": seed,
                    "settings_source": "study" if source != FIXED_SETTINGS else FIXED_SETTINGS,
                    **({"best_trial": source} if source != FIXED_SETTINGS else {}),
                    **params,
                    **schedule,
                },
                tuned_settings(config, backbone, params),
            )
            model = build_model(config, backbone, data_dir, seed)
            log_metrics({"parameters": float(sum(parameter.numel() for parameter in model.parameters()))})
            history = train_model(
                model, records, tuned_settings(config, backbone, params), schedule["steps"], seed, schedule["log_every"]
            )
            log_losses(history)

            # keep the model, then predict every split and keep the predictions as artifacts
            model_dir = data_dir / "final" / "models" / f"{name}-{tier}"
            if model_dir.exists():
                shutil.rmtree(model_dir)
            model.save_pretrained(model_dir)
            # resolved, since a tracked run's own folder is a snapshot removed after it
            set_tags({"model_dir": str(model_dir.resolve())})
            model = model.to("cuda").eval()
            with tempfile.TemporaryDirectory() as out_dir:
                log_metrics(predict_entries(model, config, Path(out_dir)))
                log_artifacts(Path(out_dir), artifact_path="predictions")
            model = None
            free_gpu()


def repredict(
    experiment: GlinerExperiment,
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
    prediction_set: str,
    tier: str,
    worker: tuple[int, int],
) -> None:
    """Re-predict the saved models of an earlier round's seeded runs, each in a run of its own.

    The config's `repredictions` names each set: the round whose runs it re-predicts, their training data,
    and optionally `prompt_labels`, which prompts an entry with another entry's label strings. Each finished
    run of the tier the set selects is loaded from the folder `train` saved it to,
    `final/models/<run name>-<tier>/` in the data folder, and predicts every split as `predict_entries` does,
    so its predictions reach the config's `prediction_floor`. The new run's variant is the source's with the
    set's name after it. A source run that a finished run of this tier already re-predicted into that variant,
    by its `source_run_id` tag, is skipped.

    Args:
        experiment: The experiment the runs belong to.
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder.
        backbones: Backbone keys whose runs are re-predicted.
        prediction_set: The name of a set in the config's `repredictions`.
        tier: Output tier. The sources use this tier unless the set specifies another.
        worker: This worker's index and the worker count.

    Raises:
        ValueError: If the experiment has no MLflow experiment yet.
        FileNotFoundError: If a source run's saved model folder is missing.
    """
    import mlflow
    from gliner import GLiNER

    # read the set, then find its source runs and skip those already re-predicted
    spec = config["repredictions"][prediction_set]
    run_config = {**config, "prompt_labels": spec.get("prompt_labels", {})}
    if spec["training_data"] == SUK:
        run_config.update(config["suk"], training_data=SUK)
        run_config.pop("pile_ner", None)
    filters = {key: spec[key] for key in ("entries", "splits") if key in spec}
    source_tier = spec.get("source_tier", tier)
    client = mlflow.MlflowClient(resolve_tracking_uri(None))
    stored = client.get_experiment_by_name(experiment.mlflow_experiment)
    if stored is None:
        raise ValueError(f"MLflow experiment {experiment.mlflow_experiment!r} holds no runs to re-predict")
    ensure_experiment(experiment.mlflow_experiment)
    sources = [
        source
        for source in client.search_runs(
            [stored.experiment_id],
            filter_string=(
                f"tags.tier = '{source_tier}' and tags.round = '{spec['source_round']}' and tags.type = 'baseline' "
                f"and params.training_data = '{spec['training_data']}' and attributes.status = 'FINISHED'"
            ),
            max_results=10_000,
        )
        if source.data.tags.get("backbone") in backbones
    ]
    # check the full source inventory before skipping finished predictions
    expected = spec.get("expected_sources")
    if tier == "scratch" and "scratch_seed" in spec:
        sources = [s for s in sources if s.data.tags["seed"] == str(spec["scratch_seed"])]
        expected = len(backbones)
    if expected is not None and len(sources) != expected:
        raise ValueError(f"{prediction_set}: expected {expected} sources, found {len(sources)}")
    if "source_table" in spec:
        with (experiment.folder / spec["source_table"]).open() as table:
            registered = {(r["run_id"], r["variant"], r["seed"]) for r in csv.DictReader(table)}
        actual = {(s.info.run_id, s.data.tags["variant"], s.data.tags["seed"]) for s in sources}
        if not actual <= registered or (tier == "tracked" and actual != registered):
            raise ValueError(f"{prediction_set}: source runs differ from {spec['source_table']}")
    done = {
        (run.data.tags.get("source_run_id"), run.data.tags.get("variant"))
        for run in client.search_runs(
            [stored.experiment_id],
            filter_string=f"tags.tier = '{tier}' and attributes.status = 'FINISHED'",
            max_results=10_000,
        )
    }
    planned = sorted(
        (
            source
            for source in sources
            if (source.info.run_id, f"{source.data.tags['variant']}-{prediction_set}") not in done
        ),
        key=lambda source: source.info.run_name or "",
    )
    logger.info("repredict %d of %d source runs", len(planned), len(sources))

    for index, source in enumerate(worker_share(planned, worker), start=1):
        logger.info("step %d/%d %s", index, len(planned), prediction_set)
        model_dir = data_dir / "final" / "models" / f"{source.info.run_name}-{source_tier}"
        if not model_dir.is_dir():
            raise FileNotFoundError(f"run {source.info.run_name!r} has no saved model at {model_dir}")
        variant = f"{source.data.tags['variant']}-{prediction_set}"
        tags = {
            **run_tags(experiment, variant, "baseline", tier),
            "backbone": source.data.tags["backbone"],
            "seed": source.data.tags["seed"],
            "source_run_id": source.info.run_id,
        }
        with mlflow_run(f"repredict-{prediction_set}-{source.info.run_name}", tags=tags):
            log_run_inputs(
                run_config,
                config_path,
                {
                    "source_run_id": source.info.run_id,
                    "model_dir": str(model_dir.resolve()),
                    "prediction_set": prediction_set,
                },
                None,
            )
            model = GLiNER.from_pretrained(str(model_dir)).to("cuda").eval()
            with tempfile.TemporaryDirectory() as out_dir:
                log_metrics(predict_entries(model, run_config, Path(out_dir), **filters))
                log_artifacts(Path(out_dir), artifact_path="predictions")
            model = None
            free_gpu()


def score_released(experiment: GlinerExperiment, config: Mapping[str, Any], config_path: Path, tier: str) -> None:
    """Score the public GLiNER model the config's `released` block names, as released, on every split.

    Args:
        experiment: The experiment the run belongs to.
        config: The experiment config.
        config_path: Where the config was read from.
        tier: The run tier tag.
    """
    from gliner import GLiNER

    released = config["released"]
    ensure_experiment(experiment.mlflow_experiment)
    with mlflow_run(f"score-{RELEASED_VARIANT}", tags=run_tags(experiment, RELEASED_VARIANT, "baseline", tier)):
        log_run_inputs(config, config_path, {"model": released["model"], "revision": released["revision"]}, None)
        model = GLiNER.from_pretrained(released["model"], revision=released["revision"]).to("cuda").eval()
        log_metrics({"parameters": float(sum(parameter.numel() for parameter in model.parameters()))})
        with tempfile.TemporaryDirectory() as out_dir:
            log_metrics(predict_entries(model, config, Path(out_dir)))
            log_artifacts(Path(out_dir), artifact_path="predictions")


# ===============================
# Entry point
# ===============================


def run(
    experiment: GlinerExperiment,
    command: str,
    *,
    config_path: Path | None = None,
    data_dir: Path | None = None,
    backbones: list[str] | None = None,
    gpus: str | None = None,
    worker_command: list[str] | None = None,
    tier: str = "scratch",
    seed_set: str | None = None,
    training_data: str = PILE_NER,
    prediction_set: str | None = None,
) -> int:
    """Check the inputs, then run one step, once per GPU when several are named.

    With several GPUs, `worker_command` is started once per GPU, each with the
    GPU and its worker index in its environment, and each works its share. The
    calling script passes its own command line, so every worker reruns it.

    Args:
        experiment: The experiment the runs belong to.
        command: `smoke`, `sweep`, `search`, `train`, `repredict` or `score-released`.
        config_path: The experiment config; the experiment's own when omitted.
        data_dir: The experiment's data folder; the experiment's own when omitted.
        backbones: Backbone keys; when omitted, the config's smoke list for `smoke`, the backbones without
            fixed settings for `search`, and every backbone otherwise.
        gpus: Comma-separated GPU ids, one worker per GPU.
        worker_command: The command each worker runs; required with several GPUs.
        tier: `scratch` for a test run, `tracked` for a run a conclusion cites.
        seed_set: A seed list of the config for `train`; `compared` for `pile-ner+suk`, `r2` for `suk`,
            `default` otherwise.
        training_data: `pile-ner`, `pile-ner+suk`, or `suk` (excluded from `TRAINING_DATA` because older
            scripts pass `TRAINING_DATA` to CLI choices and `run` gates `suk` to Round 2).
        prediction_set: The config's re-prediction set `repredict` runs.

    Returns:
        The exit code: 0, or 1 when a worker failed.

    Raises:
        ValueError: If the command is unknown, `search` is given a backbone with fixed settings, a tracked run
            has no MLflow server, several GPUs come without a worker command, `score-released` is given
            several GPUs, `repredict` is given no set or one the config's `repredictions` does not name, or
            `repredict` finds no MLflow experiment.
        FileNotFoundError: If `repredict` finds a source run without its saved model.
    """
    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}; known: {COMMANDS}")
    gpu_ids = gpus.split(",") if gpus else []
    if len(gpu_ids) > 1 and worker_command is None:
        raise ValueError(f"several GPUs ({gpus}) need a worker_command to start once per GPU")
    if command == "score-released" and len(gpu_ids) > 1:
        raise ValueError(f"score-released scores one model once; give it one GPU, not {gpus}")
    if tier == "tracked" and not os.environ.get(TRACKING_URI_ENV, "").startswith(("http://", "https://")):
        raise ValueError(f"a tracked run logs to an MLflow server; {TRACKING_URI_ENV} must be an http(s) URL")

    # read the config and settle the backbones
    config_path = config_path or experiment.config_path
    data_dir = data_dir or experiment.data_dir
    config = load_yaml(config_path)
    if command == "sweep" and (training_data != SUK or tier != "scratch"):
        raise ValueError("the encoder sweep requires scratch SUK training")
    if training_data == SUK and command != "repredict":
        if experiment.round != "R2" or command not in {"smoke", "train", "sweep"} or seed_set not in {None, "r2"}:
            raise ValueError("SUK requires round R2 and its seed set")
        seed_set = "r2"
        config.update(config.pop("suk"), training_data=SUK)
        config.pop("pile_ner")
        config["backbones"] = {
            key: {k: v for k, v in config["backbones"][key].items() if k != "settings"} for key in config["checkpoints"]
        }
    sets = sorted(config.get("repredictions", {}))
    if command == "repredict" and prediction_set not in sets:
        raise ValueError(f"repredict needs a set of the config's repredictions, one of {sets}; got {prediction_set!r}")
    tunable = [key for key, spec in config["backbones"].items() if "settings" not in spec]
    defaults = {"smoke": config["smoke"]["backbones"], "search": tunable}
    if command == "repredict" and config["repredictions"][prediction_set]["training_data"] == SUK:
        defaults["repredict"] = config["suk"]["checkpoints"]
    backbones = backbones or defaults.get(command, list(config["backbones"]))
    fixed = [backbone for backbone in backbones if "settings" in config["backbones"].get(backbone, {})]
    if command == "search" and fixed:
        raise ValueError(f"backbones {fixed} train at fixed settings from the config; search tunes none of them")
    check_config(config, backbones)
    if command in {"search", "train", "sweep"}:
        check_smoke(config, backbones, data_dir)
    if training_data == SUK and command == "train":
        for key in backbones:
            rate = config["selected_rates"].get(key)
            if rate not in config["encoder_rates"]:
                raise ValueError(f"pin a swept encoder learning rate for {key} before training")
            config["backbones"][key]["settings"] = {**config["head"], "lr_encoder": rate}

    # pin one GPU, or start one worker per GPU once the inputs are on disk
    if gpu_ids and WORKER_INDEX_ENV not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        if len(gpu_ids) > 1:
            assert worker_command is not None
            if command != "repredict":
                if training_data != SUK:
                    load_pile_ner(config, data_dir)
                for backbone in backbones:
                    prepare_backbone(config, backbone, data_dir)
            workers = [
                subprocess.Popen(
                    worker_command,
                    env={
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": gpu,
                        WORKER_INDEX_ENV: str(index),
                        WORKER_COUNT_ENV: str(len(gpu_ids)),
                    },
                )
                for index, gpu in enumerate(gpu_ids)
            ]
            statuses = [process.wait() for process in workers]
            return int(any(statuses))
    worker = (int(os.environ.get(WORKER_INDEX_ENV, "0")), int(os.environ.get(WORKER_COUNT_ENV, "1")))

    # run the step
    if command == "smoke":
        smoke(experiment, config, config_path, data_dir, worker_share(backbones, worker), tier)
    elif command == "sweep":
        sweep(experiment, config, config_path, data_dir, worker_share(backbones, worker))
    elif command == "search":
        search(experiment, config, config_path, data_dir, backbones, tier, worker)
    elif command == "train":
        seeds = config["seeds"][seed_set or ("compared" if training_data == PILE_NER_SUK else "default")]
        train(experiment, config, config_path, data_dir, backbones, seeds, training_data, tier, worker)
    elif command == "repredict":
        assert prediction_set is not None
        repredict(experiment, config, config_path, data_dir, backbones, prediction_set, tier, worker)
    else:
        score_released(experiment, config, config_path, tier)
    return 0
