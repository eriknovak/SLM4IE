"""Audit model inputs and run scratch fits without selecting on test scores.

Args:
    layer: data, training, resources or plant.
    --tokenizer: Local tokenizer directory for data-only checks.
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/sanity.py data
"""

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import torch
from transformers import AutoTokenizer, set_seed

from train_tasks import (
    CONFIG,
    DATA,
    DEVICE,
    ENTITIES,
    EXPORTS,
    HERE,
    PRIMARY,
    PROJECT,
    SETTINGS,
    VARIANTS,
    Model,
    SpanTaggingHead,
    batch_inputs,
    digest,
    evaluate,
    load_split,
    optimizer_for,
    reload_best,
    run_tags,
    score_document,
    scores,
    update,
    verify_inputs,
)

sys.path.insert(0, str(HERE.parents[2] / "tools"))
from table_rules import save_table  # noqa: E402

# ===============================
# Data
# ===============================


def misaligned(row, feature, names, field, expected):
    """Compare each group of model tokens with its independently encoded word."""
    groups = [[] for _ in row["words"]]
    for token, group in zip(feature["input_ids"], feature["groups"], strict=True):
        if group:
            groups[group - 1].append(token)
    return groups != expected or [names[i] for i in feature["labels"]] != row[field] or feature["heads"] != row["heads"]


def input_checks(label, features, unknown, ids, documents):
    return [
        (label + " repeated documents", len(ids & documents), 0),
        (label + " unknown tokens", sum(f["input_ids"].count(unknown) for f in features), 0),
        (label + " empty targets", sum(all(x == -100 for x in f["labels"]) for f in features), 0),
    ]


def cut_count(expected, features):
    observed = [[] for _ in expected]
    for f in features:
        observed[f["example"]].extend(x for x, o in zip(f["input_ids"], f["offsets"], strict=True) if o is not None)
    return sum(x != y for x, y in zip(expected, observed, strict=True))


def data_checks(tokenizer):
    """Check all examples before training, keeping decoded samples outside git."""
    reports = []
    samples = []
    rng = random.Random(107)
    for task in PRIMARY:
        names = None
        documents = set()
        for split in ["train", "val", "test", "transfer"] if task == "ner" else ["train", "val", "test"]:
            batch, names = load_split(
                task, "test" if split == "transfer" else split, tokenizer, names, split == "transfer"
            )
            label = f"{task} {split}"
            ids = {r["document"] for r in batch.rows}
            features = batch.features
            reports.extend(input_checks(label, features, tokenizer.unk_token_id, ids, documents))
            documents.update(ids)
            if task == "ner":
                # gold tags through the real decoder expose unreachable boundaries
                eye = np.eye(len(names), dtype=np.float32)
                logits = [eye[np.maximum(f["labels"], 0)] for f in features]
                decoded = SpanTaggingHead().decode(batch.rows, features, logits, ENTITIES)
                missed = sum(
                    len(r["spans"]) - score_document(p, r["spans"]).strict.true_positives
                    for r, p in zip(batch.rows, decoded, strict=True)
                )
                reports.append((label + " unrepresentable entity boundaries", missed, None))
                expected = tokenizer(
                    [r["text"] for r in batch.rows], add_special_tokens=False, truncation=False, verbose=False
                )["input_ids"]
                reports.append((label + " cut documents", cut_count(expected, features), 0))
            else:
                bad = 0
                words = sorted({word for r in batch.rows for word in r["words"]})
                tokens = tokenizer([[word] for word in words], is_split_into_words=True, add_special_tokens=False)[
                    "input_ids"
                ]
                lookup = dict(zip(words, tokens, strict=True))
                for r, f in zip(batch.rows, features, strict=True):
                    bad += misaligned(
                        r, f, names, "tags" if task == "pos" else "relations", [lookup[w] for w in r["words"]]
                    )
                reports.append((label + " misaligned sentences", bad, 0))
            for index in rng.sample(range(len(features)), 32):
                inputs = batch_inputs([features[index]], task, torch.device("cpu"))
                text = tokenizer.decode(inputs["input_ids"][0].tolist())
                targets = [names[x] for x in inputs["labels"][0].tolist() if x != -100]
                if task == "parse":
                    targets = list(zip(targets, inputs["heads"][0].tolist(), strict=True))
                samples.append(
                    dict(split=label, item=index, input=json.dumps(text, ensure_ascii=False), label=json.dumps(targets))
                )
    save_table(samples, DATA / "interim/tables/sanity-model-inputs-by-split.csv")
    return reports


# ===============================
# Scratch training
# ===============================


def overfit(task, names, features, blank):
    """Count training examples the encoder cannot memorize in a small batch."""
    set_seed(1)
    model = Model(EXPORTS / VARIANTS[0], task, names).to(DEVICE).eval()
    optimizer = optimizer_for(model, SETTINGS)
    batch = batch_inputs(features, task)
    if blank:
        batch["input_ids"] = torch.where(batch["attention_mask"].bool(), 4, 0)
    for step in range(250):
        loss = update(model, batch, optimizer)
        if step == 0:
            initial = loss
        if step % 25 == 24:
            with torch.no_grad():
                _, output = model(**batch)
                labels, heads = model.head.decode(output)
                errors = labels != batch["labels"]
                if heads is not None:
                    errors |= heads != batch["heads"]
                wrong = errors.any(dim=1).sum().item()
            if wrong == 0:
                break
    print(f"{task} blank={blank} initial={initial:.4f} final={loss:.4f} errors={wrong}", flush=True)
    return wrong


def fit_checks(task, real, blank):
    return [(task + " items not fitted", real, 0), (task + " blanked fits as well", int(blank <= real), 0)]


def training_checks(tokenizer):
    """Overfit sixteen short varied items with and without lexical information."""
    reports = []
    for task in PRIMARY:
        train, names = load_split(task, "train", tokenizer)
        features = [f for f in train.features if 8 <= len(f["input_ids"]) <= 64 and max(f["labels"]) > 0][:16]
        if len(features) != 16:
            raise ValueError(f"{task}: fewer than 16 suitable items")
        real = overfit(task, names, features, False)
        blank = overfit(task, names, features, True)
        reports.extend(fit_checks(task, real, blank))
    return reports


def smoke(task, variant, train, validation, names):
    """Measure an actual large batch, timed training and validation with reload."""
    set_seed(1)
    torch.cuda.reset_peak_memory_stats()
    model = Model(EXPORTS / variant, task, names).to(DEVICE)
    optimizer = optimizer_for(model, SETTINGS)
    size = SETTINGS["batch_size"]
    features = train.features
    largest = sorted(features, key=lambda f: len(f["input_ids"]), reverse=True)[:size]
    update(model, batch_inputs(largest, task), optimizer)
    peak = 100 * torch.cuda.max_memory_allocated() / torch.cuda.get_device_properties(0).total_memory

    # sample ordinary shuffled batches to estimate elapsed time
    rng = random.Random(1)
    start = time.monotonic()
    loading = 0
    for _ in range(50):
        before = time.monotonic()
        inputs = batch_inputs(rng.sample(features, size), task)
        loading += time.monotonic() - before
        loss = update(model, inputs, optimizer)
    elapsed = time.monotonic() - start
    before = time.monotonic()
    counts = evaluate(model, validation)
    validation_time = time.monotonic() - before
    metric = scores(counts)[PRIMARY[task]]
    repeated = evaluate(model, validation)
    with TemporaryDirectory(dir=DATA / "interim") as temporary:
        path = Path(temporary)
        torch.save(model.state_dict(), path / "best.pt")
        storage = 100 * 27 * (path / "best.pt").stat().st_size / shutil.disk_usage(DATA).free
        reload_best(model, path)
        reloaded = evaluate(model, validation)
    seconds = elapsed / (50 * size)
    hours = (seconds * len(features) + validation_time) * CONFIG["epochs"][task] * 3 / 3600
    mlflow.log_metrics(dict(loss=loss, validation=metric, seconds_per_item=seconds, estimated_hours=hours))
    print(
        f"{task} {variant} validation={metric:.6f} seconds_per_item={seconds:.6f} estimated_hours={hours:.3f}",
        flush=True,
    )
    return resource_checks(peak, 100 * loading / elapsed, storage, counts, repeated, reloaded)


def resource_checks(peak, loading, storage, counts, repeated, reloaded):
    return [
        ("memory percent", peak, 90),
        ("loading percent", loading, 20),
        ("checkpoint space percent", storage, 90),
        ("repeat differences", int(counts != repeated), 0),
        ("reload differences", int(counts != reloaded), 0),
    ]


def resources(tokenizer):
    """Run each checkpoint and task at the configured batch size."""
    reports = []
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    for task in PRIMARY:
        train, names = load_split(task, "train", tokenizer)
        validation, _ = load_split(task, "val", tokenizer, names)
        for variant in VARIANTS:
            tags = run_tags(task, variant, 1, commit, "scratch")
            with mlflow.start_run(run_name=f"modernbert-{task}-{variant}-smoke", tags=tags):
                mlflow.log_params(SETTINGS)
                rows = smoke(task, variant, train, validation, names)
                reports.extend((f"{task} {variant} {key}", value, limit) for key, value, limit in rows)
    return reports


# ===============================
# Main
# ===============================


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", choices=["data", "training", "resources", "plant"], help="Check group")
    parser.add_argument("--tokenizer", type=Path, help="Local directory with identical tokenizer for data checks")
    return parser.parse_args()


def failed(value, limit):
    return limit is not None and value > limit


def planted_checks():
    """Run faulty measurements through the same checks and thresholds as clean inputs."""
    features = [dict(input_ids=[99], labels=[-100], example=0, offsets=[(0, 1)])]
    faults = input_checks("fault", features, 99, {1}, {1})
    faults.append(("cut document", cut_count([[99, 1]], features), 0))
    row = dict(words=["a", "b"], tags=["N", "V"], heads=[2, 0])
    feature = dict(input_ids=[1, 2], groups=[2, 1], labels=[0, 1], heads=[2, 0])
    faults.append(("swapped groups", misaligned(row, feature, row["tags"], "tags", [[1], [2]]), 0))
    faults.extend(fit_checks("fault", 1, 0))
    faults.extend(resource_checks(95, 25, 95, {"x": 1}, {"x": 0}, {"x": 2}))
    return [(name + " missed fault", int(not failed(value, limit)), 0) for name, value, limit in faults]


def run_checks(args):
    if args.layer == "plant":
        return planted_checks()
    if args.layer != "data":
        verify_inputs()
    path = args.tokenizer or EXPORTS / VARIANTS[0]
    if digest(path / "tokenizer.json") != CONFIG["sha256"]["tokenizer"]:
        raise ValueError("Different tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return {"data": data_checks, "training": training_checks, "resources": resources}[args.layer](tokenizer)


def main():
    args = get_args()
    tables = DATA / "interim/tables"
    tables.mkdir(parents=True, exist_ok=True)
    path = tables / "sanity-results-by-check.csv"
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["layer"] != args.layer]
    save_table([*rows, dict(layer=args.layer, check="unfinished", count=None, expected=None, note="unfinished")], path)
    reports = run_checks(args)
    for check, count, expected in reports:
        print(f"{check}: {count} expected={expected}", flush=True)
        rows.append(
            dict(
                layer=args.layer,
                check=check,
                count=count,
                expected=expected,
                note="reported only" if expected is None else "failed" if failed(count, expected) else "passed",
            )
        )
    save_table(rows, path)
    if any(failed(value, limit) for _, value, limit in reports):
        raise SystemExit("Failed checks in " + str(path))


if __name__ == "__main__":
    main()
