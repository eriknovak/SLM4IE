r"""Train and score GLiNER models per backbone for gliner-backbones-slovenian.

One subcommand per step of the pipeline:

- `smoke`: train each decoder briefly on GLiNER's streaming span head and
  report whether the training loss falls and the model predicts spans (D6, M1).
- `search`: one Optuna study per backbone over its training settings, each
  trial scored on the pooled ssj500k and SUK validation windows (D7, M2).
- `train`: train each backbone at its study's best settings once per seed,
  save the model and its predictions on every validation and test split
  (D5, M3, M4).
- `score-released`: score the public multilingual GLiNER as released (D10, M5).

Validation splits are scored inside the runs; test predictions are saved as
MLflow artifacts and scored only by `analysis.py`, after the pick (D3).

Every setting comes from `configs/train-backbone.yaml` beside this script. Each
run sits on one GPU, so its batch is the same on any machine (D12). With `--gpus`
naming several GPUs the script starts one worker per GPU: workers share a
study's trials, and split the backbones and seeds of `smoke` and `train`.

Args:
    smoke --backbones KEY ...           backbones to smoke-test; the config's smoke list when omitted
    search --backbones KEY ...          backbones to tune; every backbone when omitted
    train --backbones KEY ...           backbones to train; every backbone when omitted
    train --seed-set NAME               default (3 seeds) or compared (5 seeds, the pick's pair);
                                        seeds with a finished run of the tier are skipped
    train --training-data NAME          pile-ner, or pile-ner+suk for the second comparison (M4)
    --config PATH                       the experiment config
    --data-dir PATH                     the experiment's data folder
    --gpus IDS                          comma-separated GPU ids, e.g. 2,3; one worker per GPU
    --tier NAME                         scratch for a test run, tracked for a run a conclusion cites

Run it with:

    ~/.claude/skills/exp/scripts/tracking-env.sh --study gliner-backbones-slovenian -- uv run --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/gliner-backbones-slovenian/train_gliner.py \
        --gpus 0 search --backbones xlm-r-base

and on the two-GPU host, with the MLflow server reachable and a journal file for the shared study:

    MLFLOW_TRACKING_URI=http://<server>:5555 OPTUNA_STORAGE=/abs/path/optuna.journal uv run --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/gliner-backbones-slovenian/train_gliner.py \
        --gpus 2,3 --tier tracked search --backbones gams-1b
"""

import argparse
import functools
import gzip
import hashlib
import json
import logging
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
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

# torch, gliner, optuna and transformers are imported inside the functions:
# main pins CUDA_VISIBLE_DEVICES before anything touches CUDA

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
SLUG = HERE.name
REPO_ROOT = HERE.parents[3]
DEFAULT_CONFIG = HERE / "configs" / "train-backbone.yaml"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "experiments" / SLUG
TASKS_CONFIG = REPO_ROOT / "configs" / "data" / "tasks.yaml"
MLFLOW_EXPERIMENT = f"slm4ie/{SLUG}"
ROUND = "R1"
# how many of the first and of the last logged losses a smoke run averages
LOSS_WINDOW = 3
PILE_NER = "pile-ner"
PILE_NER_SUK = "pile-ner+suk"
TRAINING_DATA = (PILE_NER, PILE_NER_SUK)
SUK_TRAIN_ENTRY = "ner/suk"
SUK_ADDED_VARIANT = "suk-added"
RELEASED_VARIANT = "gliner-multi-released"
STREAMING_SPAN = "streaming span"
SPLITS = ("val", "test")
POOLED_METRIC = "val_pooled_span_f1"
BYTES_PER_GB = 1024**3
# environment variables a worker reads; main sets them for each GPU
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
        KeyError: If a backbone key is not in the config.
        ValueError: If `schedule.eval_every` does not divide `schedule.steps`.
    """
    unknown = [backbone for backbone in backbones if backbone not in config["backbones"]]
    if unknown:
        raise KeyError(f"backbones {unknown} are not in the config; known: {sorted(config['backbones'])}")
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


def entry_label_strings(config: Mapping[str, Any], entry_key: str) -> dict[str, str]:
    """Map each label of a registry entry to its fixed prompt string (D8).

    Args:
        config: The experiment config.
        entry_key: Entry key such as `ner/slavicner`.

    Returns:
        The entry's tags, each with its prompt string.

    Raises:
        KeyError: If a tag of the entry has no prompt string in the config.
    """
    tags = task_entry(entry_key).labels or []
    missing = [tag for tag in tags if tag not in config["label_strings"]]
    if missing:
        raise KeyError(f"tags {missing} of {entry_key!r} have no prompt string in the config's label_strings")
    return {tag: config["label_strings"][tag] for tag in tags}


def training_records(config: Mapping[str, Any], data_dir: Path, training_data: str) -> list[GlinerRecord]:
    """Assemble the training records: Pile-NER, plus the SUK training split for the second comparison.

    Args:
        config: The experiment config.
        data_dir: The experiment's data folder.
        training_data: `pile-ner` or `pile-ner+suk`.

    Returns:
        The training records.
    """
    records = load_pile_ner(config, data_dir)
    if training_data == PILE_NER_SUK:
        labels = entry_label_strings(config, SUK_TRAIN_ENTRY)
        conversion = task_examples_to_gliner(load_split(SUK_TRAIN_ENTRY, "train"), labels, config["window_chars"])
        logger.info("suk records=%d refused_spans=%d", len(conversion.records), conversion.refused_spans)
        records = records + conversion.records
    return records


def prepare_backbone(config: Mapping[str, Any], backbone: str, data_dir: Path) -> str:
    """Return the backbone's model id, or a local copy GLiNER can load when the hub copy needs one.

    A backbone whose config names `copy: text-decoder` is saved as its text-only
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
        ValueError: If the backbone names an unknown copy kind.
    """
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    spec = config["backbones"][backbone]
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
    """Refuse a decoder backbone that has not passed its smoke test on this machine (D6).

    Args:
        config: The experiment config.
        backbones: The backbone keys the command will run.
        data_dir: The experiment's data folder, which holds `interim/smoke/<backbone>.json`.

    Raises:
        ValueError: If a decoder's smoke result is missing or failed.
    """
    for backbone in backbones:
        if config["backbones"][backbone]["architecture"] != STREAMING_SPAN:
            continue
        path = data_dir / "interim" / "smoke" / f"{backbone}.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not result.get("passed"):
            raise ValueError(f"decoder {backbone!r} has no passed smoke test at {path}; run `smoke` first (D6)")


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
        raise RuntimeError(f"{torch.cuda.device_count()} GPUs are visible; a run sits on one, pass --gpus (D12)")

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


def predict_entry(model: Any, config: Mapping[str, Any], entry: str, examples: list[dict[str, Any]]) -> Any:
    """Predict the documents of one entry's split with the entry's label strings.

    Args:
        model: The GLiNER model, on its GPU.
        config: The experiment config.
        entry: Entry key such as `ner/suk`.
        examples: The split's examples.

    Returns:
        The `GlinerPredictions` of the documents.
    """
    settings = config["evaluation"]
    return predict_documents(
        model,
        examples,
        entry_label_strings(config, entry),
        threshold=settings["threshold"],
        batch_size=settings["batch_size"],
        max_chars=config["window_chars"],
    )


def pooled_validation(config: Mapping[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Read the validation splits that are pooled for the pick and the tuning (D3, D7).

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
        spans += predict_entry(model, config, entry, split).spans
    return score_spans(examples, spans)["span_f1"]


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


def predict_entries(model: Any, config: Mapping[str, Any], out_dir: Path) -> dict[str, float]:
    """Predict every validation and test split, save the predictions and score validation only.

    Args:
        model: The GLiNER model, on its GPU.
        config: The experiment config.
        out_dir: Folder that receives `<split>-<dataset>.jsonl.gz`, one line per document.

    Returns:
        Validation strict, relaxed and partial-overlap span F1 per entry and pooled,
        window counts, peak GPU memory in GB with the weights, and documents per
        second of inference over every split.
    """
    import torch

    settings = config["evaluation"]
    metrics: dict[str, float] = {}
    pooled_examples, pooled_spans = [], []
    documents, seconds = 0, 0.0

    # clear what training left, warm the model up, then start the memory peak
    free_gpu()
    model.inference([WARM_UP_TEXT], [config["label_strings"]["PER"]], threshold=settings["threshold"])
    torch.cuda.reset_peak_memory_stats()

    for entry in settings["entries"]:
        dataset = task_entry(entry).dataset
        for split in SPLITS:
            examples = load_split(entry, split)
            predictions = predict_entry(model, config, entry, examples)

            # save one line per document
            with gzip.open(out_dir / f"{split}-{dataset}.jsonl.gz", "wt", encoding="utf-8") as lines:
                for example, spans in zip(examples, predictions.spans, strict=True):
                    lines.write(json.dumps({"id": example["id"], "spans": spans}, ensure_ascii=False) + "\n")
            metrics[f"{split}_{dataset}_windows"] = predictions.windows
            metrics[f"{split}_{dataset}_truncated_windows"] = predictions.truncated_windows
            documents += len(examples)
            seconds += predictions.inference_seconds

            # score validation only; test waits for the pick (D3)
            if split == "val":
                scores = score_spans(examples, predictions.spans)
                for kind in ("span_f1", "span_relaxed_f1", "span_partial_f1"):
                    metrics[f"val_{dataset}_{kind}"] = scores[kind]
                if entry in settings["pooled"]:
                    pooled_examples += examples
                    pooled_spans += predictions.spans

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
        raise KeyError(f"{STORAGE_ENV} is unset; run through tracking-env.sh --study, or set a journal file path")
    storage = os.environ[STORAGE_ENV]
    return storage if "://" in storage else JournalStorage(JournalFileBackend(storage))


def study_name(config: Mapping[str, Any], backbone: str, tier: str) -> str:
    """Name the Optuna study of one backbone, so a changed config or another tier starts a new one.

    Args:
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
    return f"{SLUG}-{backbone}-{tier}-{digest}"


def run_tags(variant: str, kind: str, tier: str) -> dict[str, str]:
    """Build the tags every run of this experiment carries.

    Args:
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
        "round": ROUND,
        "branch": git_branch() or "",
        "base_commit": git_commit() or "",
        "language": "sl",
        "host": socket.gethostname(),
        "gpus": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }


def finished_run_names(tier: str) -> set[str]:
    """List the names of this experiment's finished runs of one tier.

    Args:
        tier: The run tier tag.

    Returns:
        The run names; empty when the experiment does not exist yet.
    """
    import mlflow

    client = mlflow.MlflowClient(resolve_tracking_uri(None))
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        return set()
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.tier = '{tier}' and attributes.status = 'FINISHED'",
        max_results=10_000,
    )
    return {run.info.run_name for run in runs}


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
            "pile_ner_revision": config["pile_ner"]["revision"],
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
# Subcommands
# ===============================


def smoke(config: Mapping[str, Any], config_path: Path, data_dir: Path, backbones: list[str], tier: str) -> None:
    """Train each decoder briefly and record whether its loss falls and it predicts spans.

    Writes one result per backbone to `interim/smoke/<backbone>.json`: parameter
    count, first and last losses, spans predicted on held-out records, and whether
    it passed. A backbone that fails, the library cannot build, or runs out of
    memory is recorded as failed, with its error, and the next one runs (D6).

    Args:
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder.
        backbones: This worker's backbone keys.
        tier: The run tier tag.
    """
    settings = config["smoke"]
    records = load_pile_ner(config, data_dir)

    # draw a training slice and a disjoint probe slice
    rng = random.Random(settings["seed"])
    drawn = rng.sample(records, settings["records"] + settings["probe_records"])
    train, probe = drawn[: settings["records"]], drawn[settings["records"] :]

    ensure_experiment(MLFLOW_EXPERIMENT)
    for backbone in backbones:
        with mlflow_run(f"smoke-{backbone}", tags=run_tags(backbone, "smoke", tier)):
            log_run_inputs(
                config,
                config_path,
                {"backbone": config["backbones"][backbone]["model"], **settings},
                tuned_settings(config, backbone, {}),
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
                    tuned_settings(config, backbone, {}),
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
                )
                result["passed"] = result["last_loss"] < result["first_loss"] and result["predicted_spans"] > 0
            except Exception as error:  # noqa: BLE001 - any failure of a backbone fails its smoke test (D6)
                logger.exception("backbone=%s smoke test failed", backbone)
                result["error"] = f"{type(error).__name__}: {error}"
                result["passed"] = False
                set_tags({"error": result["error"][:250]})

            log_metrics({key: float(value) for key, value in result.items() if key not in {"backbone", "error"}})
            out = data_dir / "interim" / "smoke" / f"{backbone}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2), encoding="utf-8")
            logger.info("smoke %s", json.dumps(result))
            model = None
            free_gpu()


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
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
    tier: str,
    worker: tuple[int, int],
) -> None:
    """Run one Optuna study per backbone over its training settings (D7).

    The study stops once `trials` trials have completed or been stopped; parallel
    workers share it, and may finish one trial more between them.

    Args:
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
    ensure_experiment(MLFLOW_EXPERIMENT)

    for backbone in backbones:
        name = study_name(config, backbone, tier)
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

        tags = {**run_tags(backbone, "tuning", tier), "study": name}
        study.optimize(
            lambda trial, backbone=backbone, tags=tags: run_trial(
                trial, config, config_path, data_dir, backbone, records, validation, tags
            ),
            callbacks=[MaxTrialsCallback(config["search"]["trials"], states=finished)],
        )
        logger.info("study=%s best=%.4f params=%s", name, study.best_value, study.best_params)


def train(
    config: Mapping[str, Any],
    config_path: Path,
    data_dir: Path,
    backbones: list[str],
    seeds: list[int],
    training_data: str,
    tier: str,
    worker: tuple[int, int],
) -> None:
    """Train each backbone at its study's best settings once per seed, save the model and its predictions.

    A seed whose run of the same tier already finished is skipped, so a larger seed set adds only its new seeds.

    Args:
        config: The experiment config.
        config_path: Where the config was read from.
        data_dir: The experiment's data folder; models go to `final/models/<run name>-<tier>/`.
        backbones: Backbone keys to train.
        seeds: Training seeds.
        training_data: `pile-ner`, or `pile-ner+suk` for the second comparison.
        tier: The run tier tag; a run trains from the study of the same tier.
        worker: This worker's index and the worker count.

    Raises:
        ValueError: If a backbone's study holds no completed trial.
    """
    import optuna

    # find every backbone's best settings before training any
    best = {}
    for backbone in backbones:
        study = optuna.load_study(study_name=study_name(config, backbone, tier), storage=study_storage())
        if not any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
            raise ValueError(f"study {study.study_name!r} holds no completed trial to train {backbone!r} from")
        best[backbone] = study.best_trial

    schedule = config["schedule"]
    records = training_records(config, data_dir, training_data)
    variant_of = {PILE_NER: None, PILE_NER_SUK: SUK_ADDED_VARIANT}
    ensure_experiment(MLFLOW_EXPERIMENT)

    # name each run, and skip a seed this tier already trained so a larger seed set adds only its new seeds
    planned = []
    for backbone in backbones:
        variant = variant_of[training_data] or backbone
        for seed in seeds:
            name = f"train-{backbone}-seed{seed}" if variant == backbone else f"train-{variant}-{backbone}-seed{seed}"
            planned.append((backbone, seed, variant, name))
    finished = finished_run_names(tier)
    for name in sorted(finished & {name for *_, name in planned}):
        logger.info("skip %s: a finished %s run of it exists", name, tier)
    planned = [run for run in planned if run[3] not in finished]

    for backbone, seed, variant, name in worker_share(planned, worker):
        tags = {**run_tags(variant, "baseline", tier), "backbone": backbone, "seed": str(seed)}

        with mlflow_run(name, tags=tags):
            params = best[backbone].params
            log_run_inputs(
                config,
                config_path,
                {
                    "backbone": config["backbones"][backbone]["model"],
                    "training_data": training_data,
                    "seed": seed,
                    "best_trial": best[backbone].number,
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
            set_tags({"model_dir": str(model_dir)})
            model = model.to("cuda").eval()
            with tempfile.TemporaryDirectory() as out_dir:
                log_metrics(predict_entries(model, config, Path(out_dir)))
                log_artifacts(Path(out_dir), artifact_path="predictions")
            model = None
            free_gpu()


def score_released(config: Mapping[str, Any], config_path: Path, tier: str) -> None:
    """Score the public multilingual GLiNER as released on every split (D10).

    Args:
        config: The experiment config.
        config_path: Where the config was read from.
        tier: The run tier tag.
    """
    from gliner import GLiNER

    released = config["released"]
    ensure_experiment(MLFLOW_EXPERIMENT)
    with mlflow_run(f"score-{RELEASED_VARIANT}", tags=run_tags(RELEASED_VARIANT, "baseline", tier)):
        log_run_inputs(config, config_path, {"model": released["model"], "revision": released["revision"]}, None)
        model = GLiNER.from_pretrained(released["model"], revision=released["revision"]).to("cuda").eval()
        log_metrics({"parameters": float(sum(parameter.numel() for parameter in model.parameters()))})
        with tempfile.TemporaryDirectory() as out_dir:
            log_metrics(predict_entries(model, config, Path(out_dir)))
            log_artifacts(Path(out_dir), artifact_path="predictions")


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="the experiment config")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="the experiment's data folder")
    parser.add_argument("--gpus", help="comma-separated GPU ids, e.g. 2,3; one worker per GPU")
    parser.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="the run tier tag")
    commands = parser.add_subparsers(dest="command", required=True)
    smoke_parser = commands.add_parser("smoke", help="smoke-test decoders on the streaming span head")
    smoke_parser.add_argument("--backbones", nargs="+", help="backbone keys; the config's smoke list when omitted")
    search_parser = commands.add_parser("search", help="tune each backbone's training settings")
    search_parser.add_argument("--backbones", nargs="+", help="backbone keys; every backbone when omitted")
    train_parser = commands.add_parser("train", help="train each backbone at its tuned settings over seeds")
    train_parser.add_argument("--backbones", nargs="+", help="backbone keys; every backbone when omitted")
    train_parser.add_argument(
        "--seed-set", choices=["default", "compared"], help="the config's seed list; compared for pile-ner+suk"
    )
    train_parser.add_argument("--training-data", choices=TRAINING_DATA, default=PILE_NER, help="training records")
    commands.add_parser("score-released", help="score the public multilingual GLiNER as released")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Check the inputs, then dispatch the subcommand, once per GPU when several are named.

    Args:
        args: Parsed command-line arguments.
    """
    config = load_yaml(args.config)
    default_backbones = config["smoke"]["backbones"] if args.command == "smoke" else list(config["backbones"])
    backbones = getattr(args, "backbones", None) or default_backbones
    check_config(config, backbones)
    if args.tier == "tracked" and not os.environ.get(TRACKING_URI_ENV, "").startswith(("http://", "https://")):
        raise ValueError(f"a tracked run logs to an MLflow server; {TRACKING_URI_ENV} must be an http(s) URL")
    if args.command in {"search", "train"}:
        check_smoke(config, backbones, args.data_dir)
    if args.command == "score-released" and len((args.gpus or "").split(",")) > 1:
        raise ValueError(f"score-released scores one model once; give it one GPU, not --gpus {args.gpus}")

    # pin one GPU, or start one worker per GPU once the inputs are on disk
    if args.gpus and WORKER_INDEX_ENV not in os.environ:
        gpu_ids = args.gpus.split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        if len(gpu_ids) > 1:
            load_pile_ner(config, args.data_dir)
            for backbone in backbones:
                prepare_backbone(config, backbone, args.data_dir)
            workers = [
                subprocess.Popen(
                    [sys.executable, __file__, *sys.argv[1:]],
                    env={
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": gpu,
                        WORKER_INDEX_ENV: str(index),
                        WORKER_COUNT_ENV: str(len(gpu_ids)),
                    },
                )
                for index, gpu in enumerate(gpu_ids)
            ]
            codes = [worker.wait() for worker in workers]
            sys.exit(1 if any(codes) else 0)
    worker = (int(os.environ.get(WORKER_INDEX_ENV, "0")), int(os.environ.get(WORKER_COUNT_ENV, "1")))

    if args.command == "smoke":
        smoke(config, args.config, args.data_dir, worker_share(backbones, worker), args.tier)
    elif args.command == "search":
        search(config, args.config, args.data_dir, backbones, args.tier, worker)
    elif args.command == "train":
        seed_set = args.seed_set or ("compared" if args.training_data == PILE_NER_SUK else "default")
        seeds = config["seeds"][seed_set]
        train(config, args.config, args.data_dir, backbones, seeds, args.training_data, args.tier, worker)
    elif args.command == "score-released":
        score_released(config, args.config, args.tier)


if __name__ == "__main__":
    main(get_args())
