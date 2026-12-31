"""Run Round 2 per-checkpoint rate sweep, five-seed training and split-seed control.

Args:
    --results: Directory name under experiment interim data for outputs.
    --sweep: Run the seed-0 encoder learning-rate sweep and save selected-rates.json.
    --rates: Path to selected-rates.json for tracked training (default: <interim>/round-two-sweep/selected-rates.json).
    --check-splits: Verify ssj_ud cross-split disjointness, label counts and unrepresentable NER boundaries.
    --smoke: Validate a short fit on the selected rate before tracked training.
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/train_tasks_r2.py --sweep --results round-two-sweep
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import mlflow
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from compare_scores import PRIMARY, verify_identity
from compare_scores_r2 import (
    CONFIG_R2,
    CONTROL_PARENT,
    CONTROL_SEEDS,
    CONTROL_VARIANT,
    SEEDS_R2,
    VARIANTS_R2,
    compare_r2,
)
from prepare_tasks import HERE, PROJECT, SLUG, digest, read_rows
from slm4ie.evaluation.scoring import score_document
from slm4ie.finetune.heads.token import SpanTaggingHead
from train_tasks import (
    CONFIG,
    DATA,
    DEVICE,
    ENTITIES,
    EXPORTS,
    FINAL,
    Model,
    batch_inputs,
    load_split,
    optimizer_for,
    reload_best,
    scores,
    update,
    verify_inputs,
    write_counts,
)

sys.path.insert(0, str(HERE.parents[2] / "tools"))
from table_rules import save_table  # noqa: E402

# ===============================
# Constants
# ===============================

SETTINGS_R2 = CONFIG_R2["training"]
VARIANT_CHECKPOINTS = CONFIG_R2["variants"]
SWEEP_RATES = [float(r) for r in CONFIG_R2["sweep_rates"]]
EDGE_EXTENSIONS = {float(k): float(v) for k, v in CONFIG_R2["sweep_edge_extensions"].items()}
SWEEP_SEED = int(CONFIG_R2["sweep_seed"])


# ===============================
# Scoring
# ===============================


def score_documents_r2(task, rows, predictions, parents, names):
    """Pool per-document counts including per-label NER and per-tag POS F1 numerators/denominators."""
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
            for label in ENTITIES:
                c = result.by_label.get(label)
                metrics[f"label_{label}"] = [2 * c.true_positives, c.predicted + c.gold] if c else [0, 0]
                metrics[f"recall_{label}"] = [c.true_positives, c.gold] if c else [0, 0]
            continue

        gold = row["tags" if task == "pos" else "relations"]
        if task == "pos":
            for tag in names:
                metrics.setdefault(f"accuracy_{tag}", [0, 0])
                metrics.setdefault(f"tag_f1_{tag}", [0, 0])
        for j, (target, guess) in enumerate(zip(gold, predicted, strict=True)):
            if task == "pos":
                hit = int(target == guess)
                metrics["accuracy"][0] += hit
                metrics["accuracy"][1] += 1
                metrics[f"accuracy_{target}"][0] += hit
                metrics[f"accuracy_{target}"][1] += 1
                metrics[f"tag_f1_{target}"][0] += 2 * hit
                metrics[f"tag_f1_{target}"][1] += 1
                metrics[f"tag_f1_{guess}"][1] += 1
            else:
                correct = parents[i][j] == row["heads"][j]
                for name, hit in (("uas", correct), ("las", correct and target == guess)):
                    metrics[name][0] += int(hit)
                    metrics[name][1] += 1
    return {doc: dict(metrics) for doc, metrics in counts.items()}


@torch.no_grad()
def evaluate_r2(model, split):
    """Decode all windows in order and return Round 2 per-document counts."""
    task = model.head.task
    model.eval()
    predictions, parents = [], []
    size = SETTINGS_R2["batch_size"]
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
    return score_documents_r2(task, split.rows, predictions, parents, model.names)


# ===============================
# Split Audits
# ===============================


def verify_round_inputs():
    """Keep the shared loader and optimizer settings consistent with the new recipe."""
    if CONFIG["sha256"] != CONFIG_R2["sha256"] or any(
        CONFIG["training"][key] != SETTINGS_R2[key] for key in ("max_length", "max_grad_norm")
    ):
        raise ValueError("Shared input or clipping settings differ from the frozen recipe")
    verify_inputs()


def check_splits(tables: Path) -> None:
    """Verify ssj_ud cross-split disjointness and export NER boundary and per-label counts."""
    verify_round_inputs()
    tables.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(EXPORTS / "pilot-length", local_files_only=True)
    # check ssj_ud document-ID and sentence-text overlap across splits
    doc_sets, sent_sets = {}, {}
    for split in ("train", "val", "test"):
        rows = read_rows(FINAL / "ssj_ud" / f"{split}.jsonl.gz")
        doc_sets[split] = {r["document"] for r in rows}
        sent_sets[split] = {" ".join(r["words"]) for r in rows}
    overlap_rows = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap_rows.append(
            dict(
                dataset="ssj_ud",
                pair=f"{a}-{b}",
                shared_documents=len(doc_sets[a] & doc_sets[b]),
                shared_sentences=len(sent_sets[a] & sent_sets[b]),
            )
        )
    save_table(overlap_rows, tables / "r2-ssj-overlap-by-split.csv")
    if any(row["shared_documents"] for row in overlap_rows):
        raise ValueError("Slovenian-SSJ document IDs appear in multiple splits")

    # export unrepresentable entity boundaries and per-label gold counts
    boundary_rows, label_rows = [], []
    names = None
    for split, transfer in (("train", False), ("val", False), ("test", False), ("test", True)):
        batch, names = load_split("ner", split, tokenizer, names, transfer=transfer)
        eye = np.eye(len(names), dtype=np.float32)
        logits = [eye[np.maximum(f["labels"], 0)] for f in batch.features]
        decoded = SpanTaggingHead().decode(batch.rows, batch.features, logits, ENTITIES)
        total_spans = sum(len(r["spans"]) for r in batch.rows)
        missed = sum(
            len(r["spans"]) - score_document(p, r["spans"]).strict.true_positives
            for r, p in zip(batch.rows, decoded, strict=True)
        )
        boundary_rows.append(
            dict(
                dataset=batch.dataset,
                split=split,
                documents=len(batch.rows),
                gold_spans=total_spans,
                unrepresentable_spans=missed,
                unrepresentable_percent=100.0 * missed / total_spans if total_spans else 0.0,
            )
        )
        counts = Counter(span["label"] for r in batch.rows for span in r["spans"])
        docs_by_label = {
            label: sum(1 for r in batch.rows if any(s["label"] == label for s in r["spans"])) for label in ENTITIES
        }
        for label in ENTITIES:
            label_rows.append(
                dict(
                    dataset=batch.dataset,
                    split=split,
                    label=label,
                    gold_spans=counts[label],
                    documents_with_label=docs_by_label[label],
                )
            )
    save_table(boundary_rows, tables / "r2-boundary-alignment-by-split.csv")
    save_table(label_rows, tables / "r2-label-counts-by-split.csv")


# ===============================
# Training
# ===============================


def train_r2(
    model, train_split, validation, folder, seed, encoder_lr, epochs, patience, log=mlflow.log_metrics, *, smoke=False
):
    """Fit one seeded Round 2 model and verify reload parity on validation counts."""
    task = model.head.task
    size = SETTINGS_R2["batch_size"]
    features = train_split.features
    steps = math.ceil(len(features) / size) * epochs
    settings = dict(SETTINGS_R2, encoder_lr=encoder_lr)
    optimizer = optimizer_for(model, settings)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(SETTINGS_R2["warmup_ratio"] * steps), steps)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, best_counts = -1.0, 0, None
    for epoch in range(1, 2 if smoke else epochs + 1):
        model.train()
        order = torch.randperm(len(features), generator=generator).tolist()
        losses = []
        for start in tqdm(range(0, len(order), size), desc=f"{task} lr={encoder_lr:g} ep {epoch}", mininterval=10):
            batch = batch_inputs(
                [features[i] for i in order[start : start + size]], task, next(model.parameters()).device
            )
            losses.append(update(model, batch, optimizer))
            scheduler.step()

        counts = evaluate_r2(model, validation)
        score = scores(counts)[PRIMARY[task]]
        loss = float(np.mean(losses))
        log({"loss": loss, "validation": score}, step=epoch)
        print(f"epoch={epoch} loss={loss:.5f} validation={score:.6f}", flush=True)
        if score > best:
            best, best_epoch, best_counts = score, epoch, counts
            torch.save(model.state_dict(), folder / "best.pt")
        elif epoch - best_epoch >= patience:
            break
    reload_best(model, folder)
    if evaluate_r2(model, validation) != best_counts:
        raise ValueError("Selected validation counts changed on reload")
    log({"best_epoch": best_epoch, "best_validation": best})
    return best_counts, best, best_epoch


def run_tags_r2(task, variant, checkpoint, seed, commit, tier, run_type="ablation"):
    """Identify a Round 2 fit and its immutable source snapshot."""
    return dict(
        model_type="ModernBERT-base",
        model_version=CONFIG_R2["sha256"][checkpoint],
        run_type="single",
        tier=tier,
        branch=f"exp/{SLUG}",
        base_commit=commit,
        type=run_type,
        variant=variant,
        round="R2",
        task=task,
        seed=str(seed),
        hardware=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu",
        **{"mlflow.source.git.commit": commit},
    )


def select_best_rate(rate_scores: list[tuple[float, float]]) -> float:
    """Pick the highest validation score, breaking ties toward the lowest learning rate."""
    return max(rate_scores, key=lambda item: (item[1], -item[0]))[0]


# ===============================
# Sweep and Matrix
# ===============================


def run_sweep(results: Path, commit: str) -> None:
    """Run the seed-0 encoder learning-rate sweep and save selected-rates.json."""
    verify_round_inputs()
    tokenizer = AutoTokenizer.from_pretrained(EXPORTS / "pilot-length", local_files_only=True)
    selected = defaultdict(dict)
    sweep_rows = []
    for task in PRIMARY:
        training, names = load_split(task, "train", tokenizer)
        validation, _ = load_split(task, "val", tokenizer, names)
        epochs = int(CONFIG_R2["epochs"][task])
        patience = int(CONFIG_R2["patience"][task])
        for variant in VARIANTS_R2:
            checkpoint = VARIANT_CHECKPOINTS[variant]
            tried = {}

            def run_one(rate):
                tag = f"{rate:g}"
                folder = results / task / variant / tag
                summary = folder / "sweep.json"
                if summary.is_file():
                    data = json.loads(summary.read_text())
                    if any(
                        data.get(k) != v
                        for k, v in dict(
                            task=task,
                            variant=variant,
                            checkpoint=checkpoint,
                            seed=SWEEP_SEED,
                            encoder_lr=rate,
                            commit=commit,
                        ).items()
                    ):
                        raise ValueError(f"Stale sweep summary at {folder}")
                    tried[rate] = data
                    return data
                folder.mkdir(parents=True, exist_ok=True)
                set_seed(SWEEP_SEED)
                tags = run_tags_r2(task, variant, checkpoint, SWEEP_SEED, commit, "scratch", run_type="tuning")
                with mlflow.start_run(run_name=f"modernbert-r2-sweep-{task}-{variant}-{tag}", tags=tags) as run:
                    started = time.monotonic()
                    model = Model(EXPORTS / checkpoint, task, names).to(DEVICE)
                    mlflow.log_params(
                        dict(
                            **SETTINGS_R2,
                            encoder_lr=rate,
                            task=task,
                            epochs=epochs,
                            patience=patience,
                            seed=SWEEP_SEED,
                            variant=variant,
                            checkpoint=checkpoint,
                        )
                    )
                    counts, best_val, best_ep = train_r2(
                        model, training, validation, folder, SWEEP_SEED, rate, epochs, patience
                    )
                    fit_seconds = time.monotonic() - started
                    mlflow.log_metrics({"fit_seconds": fit_seconds})
                    write_counts(folder, [("val", validation.dataset, counts)])
                    data = dict(
                        tier="scratch",
                        commit=commit,
                        task=task,
                        variant=variant,
                        checkpoint=checkpoint,
                        encoder_lr=rate,
                        seed=SWEEP_SEED,
                        best_validation_points=100.0 * best_val,
                        best_epoch=best_ep,
                        fit_seconds=fit_seconds,
                        run_id=run.info.run_id,
                    )
                summary.write_text(json.dumps(data, indent=2) + "\n")
                tried[rate] = data
                return data

            for rate in SWEEP_RATES:
                run_one(rate)
            best_rate = select_best_rate([(r, d["best_validation_points"]) for r, d in tried.items()])
            # extend one step up or down only if the best rate sits on a grid edge
            if best_rate in EDGE_EXTENSIONS:
                run_one(EDGE_EXTENSIONS[best_rate])
                best_rate = select_best_rate([(r, d["best_validation_points"]) for r, d in tried.items()])
            selected[task][variant] = best_rate
            for rate in sorted(tried):
                sweep_rows.append({**tried[rate], "selected": bool(rate == best_rate)})
            print(f"sweep selected {task} {variant}: encoder_lr={best_rate:g}", flush=True)

    (results / "tables").mkdir(parents=True, exist_ok=True)
    (results / "selected-rates.json").write_text(json.dumps(selected, indent=2) + "\n")
    save_table(sweep_rows, results / "tables" / "r2-sweep-by-rate.csv")


def run_fit_r2(task, variant, checkpoint, seed, encoder_lr, commit, folder, training, validation, names):
    """Train one tracked Round 2 fit and publish run_id.txt only after reload parity."""
    if (folder / "run_id.txt").is_file():
        verify_identity(folder, task, variant, seed)
        if json.loads((folder / "model.json").read_text())["encoder_lr"] != encoder_lr:
            raise ValueError(f"Different encoder rate at {folder}")
        if (folder / "commit.txt").read_text().strip() != commit:
            raise ValueError(f"Different source revision at {folder}")
        return
    folder.mkdir(exist_ok=True, parents=True)
    set_seed(seed)
    epochs = int(CONFIG_R2["epochs"][task])
    patience = int(CONFIG_R2["patience"][task])
    tags = run_tags_r2(task, variant, checkpoint, seed, commit, "tracked")
    with mlflow.start_run(run_name=f"modernbert-r2-{task}-{variant}-{seed}", tags=tags) as run:
        started = time.monotonic()
        model = Model(EXPORTS / checkpoint, task, names).to(DEVICE)
        mlflow.log_params(
            dict(
                **SETTINGS_R2,
                encoder_lr=encoder_lr,
                task=task,
                epochs=epochs,
                patience=patience,
                seed=seed,
                variant=variant,
                checkpoint=checkpoint,
                manifest=CONFIG_R2["sha256"]["manifest"],
                labels=names,
            )
        )
        mlflow.log_artifact(str(FINAL / "manifest.json"))
        mlflow.log_dict(CONFIG_R2, "config-r2.yaml")
        counts, _, _ = train_r2(model, training, validation, folder, seed, encoder_lr, epochs, patience)
        write_counts(folder, [("val", validation.dataset, counts)])
        mlflow.log_metrics({"fit_seconds": time.monotonic() - started})
        mlflow.set_tags(
            {"checkpoint": str((folder / "best.pt").resolve()), "checkpoint_sha256": digest(folder / "best.pt")}
        )
        (folder / "commit.txt").write_text(commit)
        (folder / "model.json").write_text(
            json.dumps(dict(labels=names, task=task, variant=variant, seed=seed, encoder_lr=encoder_lr))
        )
        print(f"completed R2 {task} {variant} seed={seed} lr={encoder_lr:g} run_id={run.info.run_id}", flush=True)
    (folder / "run_id.txt").write_text(run.info.run_id)


def test_fit_r2(task, checkpoint, folder, validation, tests, names):
    """Score held-out splits only after Round 2 validation choices are committed."""
    model = Model(EXPORTS / checkpoint, task, names).to(DEVICE)
    reload_best(model, folder)
    val_counts = evaluate_r2(model, validation)
    with (folder / "counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "val" and val_counts[row["document"]][row["metric"]] != [
                int(row["numerator"]),
                int(row["denominator"]),
            ]:
                raise ValueError(f"Validation parity failure at {folder}")
    results = [("val", validation.dataset, val_counts)]
    for split in tests:
        results.append(("test", split.dataset, evaluate_r2(model, split)))
    write_counts(folder, results)
    run_id = (folder / "run_id.txt").read_text().strip()
    client = mlflow.MlflowClient()
    client.get_run(run_id)
    for split, dataset, counts in results:
        for metric, value in scores(counts).items():
            client.log_metric(run_id, f"{split}_{dataset}_{metric}", value)
    client.log_artifact(run_id, str(folder / "counts.csv"))


def run_matrix_r2(results: Path, rates_path: Path, commit: str) -> None:
    """Train 45 tracked fits plus 15 control fits, commit validation choice, then score tests."""
    verify_round_inputs()
    rates = json.loads(rates_path.read_text())
    if set(rates) != set(PRIMARY) or any(
        set(row) != set(VARIANTS_R2) or not set(row.values()) <= set(SWEEP_RATES + list(EDGE_EXTENSIONS.values()))
        for row in rates.values()
    ):
        raise ValueError("Incomplete or out-of-grid selected rates")
    results.mkdir(parents=True, exist_ok=True)
    frozen = results / "selected-rates.json"
    if frozen.exists() and json.loads(frozen.read_text()) != rates:
        raise ValueError("Rates changed after tracked training started")
    if not frozen.exists():
        frozen.write_text(json.dumps(rates, indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(EXPORTS / "pilot-length", local_files_only=True)
    validations = {}
    for task in PRIMARY:
        training, names = load_split(task, "train", tokenizer)
        validation, _ = load_split(task, "val", tokenizer, names)
        validations[task] = validation, names
        jobs = [(v, VARIANT_CHECKPOINTS[v], s, float(rates[task][v])) for s, v in product(SEEDS_R2, VARIANTS_R2)]
        jobs.extend(
            (CONTROL_VARIANT, CONFIG_R2["control"]["checkpoint"], s, float(rates[task][CONTROL_PARENT]))
            for s in CONTROL_SEEDS
        )
        times = []
        for idx, (variant, checkpoint, seed, lr) in enumerate(jobs, 1):
            folder = results / task / variant / str(seed)
            started = time.monotonic()
            run_fit_r2(task, variant, checkpoint, seed, lr, commit, folder, training, validation, names)
            times.append(time.monotonic() - started)
            print(
                f"R2 {task} fit {idx}/{len(jobs)} est remaining min={np.mean(times) * (len(jobs) - idx) / 60:.1f}",
                flush=True,
            )

    # commit validation selection before loading any test split
    compare_r2(results, results / "validation" / "tables", validation_only=True)
    for task, (validation, names) in validations.items():
        tests = [load_split(task, "test", tokenizer, names)[0]]
        if task == "ner":
            tests.append(load_split(task, "test", tokenizer, names, transfer=True)[0])
        eval_jobs = [(v, VARIANT_CHECKPOINTS[v], s) for v, s in product(VARIANTS_R2, SEEDS_R2)]
        eval_jobs.extend((CONTROL_VARIANT, CONFIG_R2["control"]["checkpoint"], s) for s in CONTROL_SEEDS)
        for variant, checkpoint, seed in eval_jobs:
            test_fit_r2(task, checkpoint, results / task / variant / str(seed), validation, tests, names)
            print(f"scored R2 {task} {variant} seed={seed}", flush=True)

    compare_r2(results, results / "tables")
    for name in ("r2-retention-by-duration.csv", "r2-recommendation-by-task.csv"):
        if (results / "validation" / "tables" / name).read_bytes() != (results / "tables" / name).read_bytes():
            raise ValueError(f"Test data altered Round 2 validation decision {name}")


# ===============================
# Main
# ===============================


def smoke_fit(rates_path, commit):
    """Exercise the selected rate and actual scheduler, stopping after the first epoch."""
    from tempfile import TemporaryDirectory

    verify_round_inputs()
    task, variant, seed = "ner", VARIANTS_R2[0], SEEDS_R2[0]
    rate = json.loads(rates_path.read_text())[task][variant]
    checkpoint = VARIANT_CHECKPOINTS[variant]
    tokenizer = AutoTokenizer.from_pretrained(EXPORTS / checkpoint, local_files_only=True)
    training, names = load_split(task, "train", tokenizer)
    validation, _ = load_split(task, "val", tokenizer, names)
    set_seed(seed)
    tags = run_tags_r2(task, variant, checkpoint, seed, commit, "scratch")
    with TemporaryDirectory(dir=DATA / "interim") as temp, mlflow.start_run(run_name="modernbert-r2-smoke", tags=tags):
        model = Model(EXPORTS / checkpoint, task, names).to(DEVICE)
        mlflow.log_params(dict(**SETTINGS_R2, encoder_lr=rate))
        _, score, _ = train_r2(
            model,
            training,
            validation,
            Path(temp),
            seed,
            rate,
            CONFIG_R2["epochs"][task],
            CONFIG_R2["patience"][task],
            smoke=True,
        )
        if not 0 < score < 1:
            raise ValueError(f"Degenerate validation score {score}")


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run one scratch epoch at the chosen encoder rate")
    parser.add_argument("--results", default="round-two", help="Directory name under experiment interim data")
    parser.add_argument("--sweep", action="store_true", help="Run seed-0 encoder learning-rate sweep")
    parser.add_argument("--rates", type=Path, help="Path to selected-rates.json from the sweep")
    parser.add_argument(
        "--check-splits", action="store_true", help="Audit ssj_ud overlap, label counts and NER boundaries"
    )
    return parser.parse_args()


def main():
    args = get_args()
    if args.check_splits:
        check_splits(DATA / "interim/round-two-audit/tables")
        return
    if not args.results or Path(args.results).name != args.results or args.results == "..":
        raise ValueError("Expected one directory name")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    if args.sweep:
        run_sweep(DATA / "interim" / args.results, commit)
        return
    rates_path = args.rates or (DATA / "interim/round-two-sweep/selected-rates.json")
    if args.smoke:
        smoke_fit(rates_path, commit)
    else:
        run_matrix_r2(DATA / "interim" / args.results, rates_path, commit)


if __name__ == "__main__":
    main()
