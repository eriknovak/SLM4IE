"""Train the matched ModernBERT comparisons and score held-out data after selection.

Args:
    --results: New or resumable directory of fit outputs under the experiment data folder.
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/train_tasks.py --results round-one
"""

import argparse
import csv
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from slm4ie.evaluation.scoring import score_document
from slm4ie.finetune.heads.token import SpanTaggingHead
from compare_scores import PRIMARY, SEEDS, VARIANTS, compare, verify_identity
from prepare_tasks import HERE, PROJECT, SLUG, digest, read_rows
from task_heads import TaskHead

# ===============================
# Constants
# ===============================

DATA = PROJECT / "data/experiments" / SLUG
FINAL = DATA / "final"
EXPORTS = DATA.parent / "modernbert-corpus-length-slovenian/final/modernbert-checkpoints"
CONFIG = yaml.safe_load((HERE / "configs/ablation-duration.yaml").read_text())
SETTINGS = CONFIG["training"]
ENTITIES = yaml.safe_load((PROJECT / "configs/data/tasks.yaml").read_text())["entries"]["ner/suk"]["labels"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===============================
# Scoring
# ===============================


def score_documents(task, rows, predictions, parents, names):
    """Pool predicted and reference counts within each document for paired resampling."""
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i, (row, predicted) in enumerate(zip(rows, predictions, strict=True)):
        metrics = counts[row["document"]]
        if task == "ner":
            result = score_document(predicted, row["spans"])
            for name, score in (
                ("strict_f1", result.strict),
                ("relaxed_f1", result.relaxed),
                ("partial_f1", result.partial),
            ):
                metrics[name] = [2 * score.true_positives, score.predicted + score.gold]
            continue

        # count syntactic words, including punctuation
        gold = row["tags" if task == "pos" else "relations"]
        if task == "pos":
            for tag in names:
                metrics.setdefault("accuracy_" + tag, [0, 0])
        for j, (target, guess) in enumerate(zip(gold, predicted, strict=True)):
            if task == "pos":
                matches = {"accuracy": target == guess, "accuracy_" + target: target == guess}
            else:
                correct = parents[i][j] == row["heads"][j]
                matches = {"uas": correct, "las": correct and target == guess}
            for name, hit in matches.items():
                metrics[name][0] += int(hit)
                metrics[name][1] += 1
    return {doc: dict(metrics) for doc, metrics in counts.items()}


def scores(counts):
    """Calculate pooled scores, retaining zero for empty metric denominators."""
    totals = defaultdict(lambda: [0, 0])
    for metrics in counts.values():
        for name, (hits, total) in metrics.items():
            totals[name][0] += hits
            totals[name][1] += total
    return {name: hits / total if total else 0.0 for name, (hits, total) in totals.items()}


# ===============================
# Data
# ===============================


@dataclass
class Split:
    dataset: str
    rows: list[dict]
    features: list[dict]


def verify_inputs(exports=EXPORTS):
    """Verify every pinned file before the first fit, including tokenizer and weights."""
    hashes = CONFIG["sha256"]
    files = {FINAL / "manifest.json": hashes["manifest"]}
    for variant in VARIANTS:
        for name, key in [("model.safetensors", variant), ("config.json", "config"), ("tokenizer.json", "tokenizer")]:
            files[exports / variant / name] = hashes[key]
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"Unexpected digest for {path}")


def load_split(task, split, tokenizer, names=None, transfer=False):
    """Read one pinned split, defining the label vocabulary on training alone."""
    dataset = ("janes_tag" if transfer else "suk") if task == "ner" else "ssj_ud"
    key = f"{dataset}/{split}.jsonl.gz"
    metadata = json.loads((FINAL / "manifest.json").read_text())[key]
    if digest(FINAL / key) != metadata["sha256"]:
        raise ValueError(f"Changed input {key}")
    rows = read_rows(FINAL / key)
    if task == "ner":
        head = SpanTaggingHead()
        features = head.encode(rows, tokenizer, ENTITIES, SETTINGS["max_length"])
        return Split(dataset, rows, features), head.output_names(ENTITIES)

    # use one word map for both grammar tasks
    field = "tags" if task == "pos" else "relations"
    if names is None:
        names = sorted({tag for r in rows for tag in r[field]})
    encoded = tokenizer([r["words"] for r in rows], is_split_into_words=True, truncation=False)
    features = []
    for i, row in enumerate(rows):
        ids = encoded["input_ids"][i]
        groups = [0 if word is None else word + 1 for word in encoded.word_ids(i)]
        if len(ids) > tokenizer.model_max_length or set(groups) - {0} != set(range(1, len(row["words"]) + 1)):
            raise ValueError(f"Incomplete word alignment at sentence {i} in {key}")
        labels = [names.index(tag) for tag in row[field]]
        features.append(dict(input_ids=ids, groups=groups, labels=labels, heads=row["heads"]))
    return Split(dataset, rows, features), names


def batch_inputs(features, task, device=DEVICE):
    """Pad model inputs and word targets separately, preserving root index zero."""

    def pad(key, value):
        return pad_sequence(
            [torch.tensor(row[key], dtype=torch.long) for row in features], batch_first=True, padding_value=value
        ).to(device)

    ids = pad("input_ids", 0)
    return dict(
        input_ids=ids,
        attention_mask=ids.ne(0).long(),
        labels=pad("labels", -100),
        groups=None if task == "ner" else pad("groups", 0),
        heads=pad("heads", -100) if task == "parse" else None,
    )


# ===============================
# Model and evaluation
# ===============================


class Model(torch.nn.Module):
    """Apply the independent task head to one local encoder export."""

    def __init__(self, path, task, names):
        super().__init__()
        self.encoder, info = AutoModel.from_pretrained(
            path, local_files_only=True, attn_implementation="sdpa", output_loading_info=True
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"Encoder weights missing or mismatched: {info}")
        self.head = TaskHead(task, self.encoder.config.hidden_size, names)
        self.names = names

    def forward(self, input_ids, attention_mask, groups, labels, heads):
        with torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return self.head(hidden, groups, labels, heads)


@torch.no_grad()
def evaluate(model, split):
    """Decode all windows in order and return matched counts for each document."""
    task = model.head.task
    model.eval()
    predictions, parents = [], []
    size = SETTINGS["batch_size"]
    for start in range(0, len(split.features), size):
        rows = split.features[start : start + size]
        _, output = model(**batch_inputs(rows, task, next(model.parameters()).device))
        if task == "ner":
            predictions.extend(output.logits.float().cpu().numpy())
        else:
            labels, heads = model.head.decode(output)
            predictions.extend([[model.names[j] for j in row if j != -100] for row in labels.tolist()])
            if heads is not None:
                parents.extend(heads.tolist())
    if task == "ner":
        predictions = SpanTaggingHead().decode(split.rows, split.features, predictions, ENTITIES)
    return score_documents(task, split.rows, predictions, parents, model.names)


# ===============================
# Training
# ===============================


def optimizer_for(model, settings):
    """Use distinct learning rates for the encoder and the randomly initialized head."""
    groups = [
        dict(params=module.parameters(), lr=settings[key])
        for module, key in [(model.encoder, "encoder_lr"), (model.head, "head_lr")]
    ]
    return torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])


def update(model, batch, optimizer):
    """Perform one optimizer step, rejecting nonfinite losses or gradients."""
    optimizer.zero_grad(set_to_none=True)
    loss, _ = model(**batch)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def train(model, train_split, validation, folder, seed, log=mlflow.log_metrics):
    """Fit one seeded model and verify that reloading preserves validation counts."""
    task = model.head.task
    size = SETTINGS["batch_size"]
    epochs = CONFIG["epochs"][task]
    features = train_split.features
    steps = math.ceil(len(features) / size) * epochs
    optimizer = optimizer_for(model, SETTINGS)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(SETTINGS["warmup_ratio"] * steps), steps)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, best_counts = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(features), generator=generator).tolist()
        losses = []
        for start in tqdm(range(0, len(order), size), desc=f"{task} epoch {epoch}", mininterval=10):
            batch = batch_inputs(
                [features[i] for i in order[start : start + size]], task, next(model.parameters()).device
            )
            losses.append(update(model, batch, optimizer))
            scheduler.step()

        # validation alone selects the epoch
        counts = evaluate(model, validation)
        score = scores(counts)[PRIMARY[task]]
        loss = float(np.mean(losses))
        log({"loss": loss, "validation": score}, step=epoch)
        print(f"epoch={epoch} loss={loss:.5f} validation={score:.6f}", flush=True)
        if score > best:
            best, best_epoch, best_counts = score, epoch, counts
            torch.save(model.state_dict(), folder / "best.pt")
        elif epoch - best_epoch >= SETTINGS["patience"]:
            break
    reload_best(model, folder)
    if evaluate(model, validation) != best_counts:
        raise ValueError("Selected validation counts changed on reload")
    log({"best_epoch": best_epoch, "best_validation": best})
    return best_counts


def reload_best(model, folder):
    """Load a locally trained state into the same architecture."""
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))


def write_counts(folder, results):
    """Write all available splits atomically without document text."""
    target = folder / "counts.csv"
    temporary = folder / "pending.csv"
    with temporary.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "dataset", "document", "metric", "numerator", "denominator"])
        for split, dataset, counts in results:
            for doc, metrics in counts.items():
                for name, (hits, total) in metrics.items():
                    writer.writerow([split, dataset, doc, name, hits, total])
    temporary.replace(target)


# ===============================
# Experiment
# ===============================


def run_tags(task, variant, seed, commit, tier):
    """Identify a single fit and its immutable source snapshot."""
    return dict(
        model_type="ModernBERT-base",
        model_version=CONFIG["sha256"][variant],
        run_type="single",
        tier=tier,
        branch=f"exp/{SLUG}",
        base_commit=commit,
        type="ablation",
        variant=variant,
        round="R1",
        task=task,
        seed=str(seed),
        hardware=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu",
        **{"mlflow.source.git.commit": commit},
    )


def run_fit(task, variant, seed, commit, folder, training, validation, names):
    """Train an independent fit. Publish its completion marker only after reload parity."""
    if (folder / "run_id.txt").is_file():
        verify_identity(folder, task, variant, seed)
        if (folder / "commit.txt").read_text() != commit:
            raise ValueError(f"Different source revision at {folder}")
        return
    folder.mkdir(exist_ok=True, parents=True)
    set_seed(seed)
    tags = run_tags(task, variant, seed, commit, "tracked")
    with mlflow.start_run(run_name=f"modernbert-{task}-{variant}-{seed}", tags=tags) as run:
        started = time.monotonic()
        model = Model(EXPORTS / variant, task, names).to(DEVICE)
        mlflow.log_params(
            dict(
                **SETTINGS,
                task=task,
                epochs=CONFIG["epochs"][task],
                seed=seed,
                variant=variant,
                manifest=CONFIG["sha256"]["manifest"],
                labels=names,
            )
        )
        mlflow.log_artifact(str(FINAL / "manifest.json"))
        mlflow.log_dict(CONFIG, "config.yaml")
        counts = train(model, training, validation, folder, seed)
        write_counts(folder, [("val", validation.dataset, counts)])
        mlflow.log_metrics({"fit_seconds": time.monotonic() - started})
        mlflow.set_tags(
            {"checkpoint": str((folder / "best.pt").resolve()), "checkpoint_sha256": digest(folder / "best.pt")}
        )
        (folder / "commit.txt").write_text(commit)
        (folder / "model.json").write_text(json.dumps(dict(labels=names, task=task, variant=variant, seed=seed)))
        print(f"completed {task} {variant} seed={seed} run_id={run.info.run_id}", flush=True)
    (folder / "run_id.txt").write_text(run.info.run_id)


def test_fit(task, variant, folder, validation, tests, names):
    """Score only after the validation decision has been written for every task."""
    model = Model(EXPORTS / variant, task, names).to(DEVICE)
    reload_best(model, folder)
    val_counts = evaluate(model, validation)
    with (folder / "counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "val" and val_counts[row["document"]][row["metric"]] != [
                int(row["numerator"]),
                int(row["denominator"]),
            ]:
                raise ValueError(f"Validation parity failure at {folder}")
    results = [("val", validation.dataset, val_counts)]
    for split in tests:
        results.append(("test", split.dataset, evaluate(model, split)))
    write_counts(folder, results)
    run_id = (folder / "run_id.txt").read_text().strip()
    client = mlflow.MlflowClient()
    # a restart on a different remote store leaves the original fit in its own store
    try:
        client.get_run(run_id)
    except mlflow.exceptions.MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        print(f"Prior store owns {run_id}, test counts available in {folder}", flush=True)
        return
    for split, dataset, counts in results:
        for metric, value in scores(counts).items():
            client.log_metric(run_id, f"{split}_{dataset}_{metric}", value)
    client.log_artifact(run_id, str(folder / "counts.csv"))


def run_matrix(results, commit):
    """Run all fits, select durations, then evaluate the held-out splits."""
    verify_inputs()
    tokenizer = AutoTokenizer.from_pretrained(EXPORTS / VARIANTS[0], local_files_only=True)
    validations = {}
    for task in PRIMARY:
        training, names = load_split(task, "train", tokenizer)
        validation, _ = load_split(task, "val", tokenizer, names)
        validations[task] = validation, names
        times = []
        for i, (seed, variant) in enumerate(product(SEEDS, VARIANTS), 1):
            folder = results / task / variant / str(seed)
            started = time.monotonic()
            run_fit(task, variant, seed, commit, folder, training, validation, names)
            times.append(time.monotonic() - started)
            print(f"{task} fit {i}/9 estimated remaining minutes={np.mean(times) * (9 - i) / 60:.1f}", flush=True)

    # commit the validation choice before loading the test splits
    compare(results, results / "validation" / "tables", validation_only=True)
    for task, (validation, names) in validations.items():
        tests = [load_split(task, "test", tokenizer, names)[0]]
        if task == "ner":
            tests.append(load_split(task, "test", tokenizer, names, transfer=True)[0])
        for variant, seed in product(VARIANTS, SEEDS):
            folder = results / task / variant / str(seed)
            test_fit(task, variant, folder, validation, tests, names)
            print(f"scored {task} {variant} seed={seed}", flush=True)
    compare(results, results / "tables")
    for name in ("retention-by-duration.csv", "recommendation-by-task.csv"):
        if (results / "validation" / "tables" / name).read_bytes() != (results / "tables" / name).read_bytes():
            raise ValueError(f"Test data altered validation decision {name}")


# ===============================
# Main
# ===============================


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Directory name under experiment interim data")
    return parser.parse_args()


def main():
    args = get_args()
    if not args.results or Path(args.results).name != args.results or args.results == "..":
        raise ValueError("Expected one directory name")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    run_matrix(DATA / "interim" / args.results, commit)


if __name__ == "__main__":
    main()
