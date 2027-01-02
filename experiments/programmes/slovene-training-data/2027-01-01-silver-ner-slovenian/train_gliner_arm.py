"""Train and evaluate SloBERTa GLiNER arms at fixed optimizer steps with shuffled prompt labels.

Subcommands:
    sweep   Rank five encoder learning rates on SUK validation for one training file (seed 0, no test access).
    train   Train one SloBERTa GLiNER arm and seed, save floor-0.05 predictions, and log to MLflow.
    smoke   Run a 50-step RTX 4080 smoke check on 16 training items and write summary.json to --output-dir.

Args:
    --config: Path to configs/gliner.yaml.
    --val-file: Locked SUK validation JSONL.GZ.
    --test-file: Locked SUK test JSONL.GZ (loaded only by `train`, never `sweep`).

Example:
    uv run --group evaluation python train_gliner_arm.py smoke --output-dir data/experiments/silver-ner-slovenian/interim/smoke

"""

import argparse
import gzip
import json
import logging
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from slm4ie.evaluation.gliner_models import GlinerRecord, predict_documents, task_examples_to_gliner
from slm4ie.evaluation.gliner_training import prepare_backbone, train_model
from slm4ie.evaluation.scoring import Counts, score_document
from slm4ie.utils.mlflow import (
    ensure_experiment,
    git_branch,
    git_commit,
    log_artifact,
    log_metrics,
    log_params,
    mlflow_run,
)
from slm4ie.utils.versioning import file_sha256

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
DEFAULT_CONFIG = EXP_DIR / "configs" / "gliner.yaml"
DEFAULT_SUK_ROOT = REPO_ROOT / "data" / "tasks" / "ner" / "suk"
MLFLOW_EXPERIMENT = "slm4ie/silver-ner-slovenian"
THRESHOLD_GRID = [round(0.05 * i, 2) for i in range(1, 20)]

# ===============================
# Data and threshold helpers
# ===============================


def load_records_jsonl(path: Path, only_parsed: bool = True) -> list[dict[str, Any]]:
    """Load task-schema NER documents from JSONL or JSONL.GZ, dropping unparsed silver rows."""
    opener = gzip.open if path.suffix == ".gz" else open
    docs: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            if only_parsed and rec.get("parsed") is False:
                continue
            docs.append(rec)
    return docs


def prepare_gliner_records(
    docs: Sequence[Mapping[str, Any]],
    label_strings: Mapping[str, str],
    window_chars: int,
    seed: int,
    shuffle_labels: bool = True,
) -> list[GlinerRecord]:
    """Convert documents to GLiNER records and optionally shuffle each record's prompt labels."""
    conversion = task_examples_to_gliner(docs, label_strings, max_chars=window_chars)
    records = list(conversion.records)
    rng = random.Random(seed)
    if shuffle_labels:
        for rec in records:
            labels = list(rec.get("ner_labels") or label_strings.values())
            rng.shuffle(labels)
            rec["ner_labels"] = labels
    rng.shuffle(records)
    return records


def pick_best_threshold(
    predictions_by_doc: Sequence[Sequence[Mapping[str, Any]]],
    gold_docs: Sequence[Mapping[str, Any]],
    grid: Sequence[float] = THRESHOLD_GRID,
) -> tuple[float, float]:
    """Select the threshold maximizing strict micro span F1 using strict `>` score comparison."""
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in grid:
        pooled = Counts()
        for preds, gold in zip(predictions_by_doc, gold_docs, strict=True):
            kept = [span for span in preds if float(span.get("score", 1.0)) > threshold]
            pooled += score_document(kept, gold.get("spans") or []).strict
        if pooled.f1 > best_f1:
            best_f1 = pooled.f1
            best_threshold = float(threshold)
    return best_threshold, best_f1


def score_predictions_at_threshold(
    predictions_by_doc: Sequence[Sequence[Mapping[str, Any]]],
    gold_docs: Sequence[Mapping[str, Any]],
    threshold: float,
) -> dict[str, float]:
    """Compute strict, relaxed containment, partial-overlap, and rare-label strict F1 using `>`."""
    pooled_strict = Counts()
    pooled_relaxed = Counts()
    pooled_partial = Counts()
    pooled_rare = Counts()
    for preds, gold in zip(predictions_by_doc, gold_docs, strict=True):
        kept = [span for span in preds if float(span.get("score", 1.0)) > threshold]
        doc_score = score_document(kept, gold.get("spans") or [])
        pooled_strict += doc_score.strict
        pooled_relaxed += doc_score.relaxed
        pooled_partial += doc_score.partial
        for rare in ("MISC", "DERIV-PER"):
            if rare in doc_score.by_label:
                pooled_rare += doc_score.by_label[rare]
    return {
        "strict_micro_f1": pooled_strict.f1,
        "relaxed_micro_f1": pooled_relaxed.f1,
        "partial_micro_f1": pooled_partial.f1,
        "rare_strict_f1": pooled_rare.f1,
        "rare_precision": pooled_rare.precision,
        "rare_recall": pooled_rare.recall,
    }


# ===============================
# Model construction and training
# ===============================


def _set_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_sloberta_gliner(cfg: Mapping[str, Any]) -> Any:
    """Instantiate a fresh GLiNER span model on EMBEDDIA/sloberta with transformers-5 fast tokenizer."""
    import torch
    from gliner import GLiNER

    data_dir = REPO_ROOT / "data" / "experiments" / "silver-ner-slovenian"
    local_model = prepare_backbone(
        {"backbones": {"sloberta": {"model": cfg["backbone"]["model_name"], "copy": "fast-tokenizer"}}},
        "sloberta",
        data_dir,
    )
    model_cfg = {**cfg["backbone"], "model_name": local_model}
    return GLiNER.from_config(model_cfg).to(dtype=torch.float32)


def train_gliner_arm(
    cfg: Mapping[str, Any],
    variant: str,
    train_docs: Sequence[Mapping[str, Any]],
    val_docs: Sequence[Mapping[str, Any]],
    test_docs: Sequence[Mapping[str, Any]] | None,
    output_dir: Path,
    seed: int,
    lr_encoder: float,
    max_steps: int | None = None,
    run_tag: str = "",
    tier: str = "scratch",
    log_mlflow: bool = True,
    dataset_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Train one SloBERTa GLiNER fit at fixed optimizer steps and save floor-0.05 predictions."""
    import torch

    _set_seeds(seed)
    tr = cfg["training"]
    label_strings = cfg["label_strings"]
    window_chars = int(cfg["window_chars"])
    steps = int(tr["max_steps"] if max_steps is None else max_steps)

    train_records = prepare_gliner_records(
        train_docs,
        label_strings=label_strings,
        window_chars=window_chars,
        seed=seed,
        shuffle_labels=bool(tr["shuffle_prompt_labels"]),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = _build_sloberta_gliner(cfg)
    suffix = f"-{run_tag}" if run_tag else ""
    run_name = f"{variant}{suffix}-seed{seed}"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    settings = {**tr, "lr_encoder": float(lr_encoder), "bf16": bool(tr["bf16"]) and device.type == "cuda"}
    history = train_model(
        model=model,
        records=train_records,
        settings=settings,
        steps=steps,
        seed=seed,
        log_every=int(tr["log_every"]),
    )
    losses = [(int(entry.get("step", i)), float(entry["loss"])) for i, entry in enumerate(history) if "loss" in entry]
    if any(not np.isfinite(val) for _, val in losses):
        raise RuntimeError(f"Non-finite training loss detected in {run_name}: {losses}")

    wall_seconds = time.perf_counter() - start_time
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    # predict validation (and test only when provided — never during LR sweep)
    model.eval()
    floor = float(cfg["prediction_floor"])
    val_out = predict_documents(
        model, val_docs, label_strings=label_strings, threshold=floor, batch_size=8, max_chars=window_chars
    )
    val_preds = val_out.spans
    picked_threshold, val_tuned_f1 = pick_best_threshold(val_preds, val_docs)
    val_tuned_all = score_predictions_at_threshold(val_preds, val_docs, threshold=picked_threshold)
    val_fixed = score_predictions_at_threshold(val_preds, val_docs, threshold=float(cfg["default_threshold"]))

    val_pred_path = run_dir / "val_predictions.jsonl"
    with open(val_pred_path, "w", encoding="utf-8") as handle:
        for doc, spans in zip(val_docs, val_preds, strict=True):
            handle.write(json.dumps({"id": doc["id"], "spans": spans}, ensure_ascii=False) + "\n")

    test_pred_path: Path | None = None
    if test_docs is not None:
        test_out = predict_documents(
            model, test_docs, label_strings=label_strings, threshold=floor, batch_size=8, max_chars=window_chars
        )
        test_pred_path = run_dir / "test_predictions.jsonl"
        with open(test_pred_path, "w", encoding="utf-8") as handle:
            for doc, spans in zip(test_docs, test_out.spans, strict=True):
                handle.write(json.dumps({"id": doc["id"], "spans": spans}, ensure_ascii=False) + "\n")

    summary = {
        "run_name": run_name,
        "variant": variant,
        "run_tag": run_tag,
        "seed": seed,
        "lr_encoder": float(lr_encoder),
        "max_steps": steps,
        "train_documents": len(train_docs),
        "train_windows": len(train_records),
        "picked_threshold": picked_threshold,
        "val_strict_micro_f1_tuned": val_tuned_f1,
        "val_relaxed_micro_f1_tuned": val_tuned_all["relaxed_micro_f1"],
        "val_partial_micro_f1_tuned": val_tuned_all["partial_micro_f1"],
        "val_strict_micro_f1_fixed05": val_fixed["strict_micro_f1"],
        "val_relaxed_micro_f1_fixed05": val_fixed["relaxed_micro_f1"],
        "val_partial_micro_f1_fixed05": val_fixed["partial_micro_f1"],
        "val_rare_strict_f1_fixed05": val_fixed["rare_strict_f1"],
        "peak_gpu_memory_gb": round(peak_mem_gb, 3),
        "wall_seconds": round(wall_seconds, 1),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if log_mlflow:
        ensure_experiment(MLFLOW_EXPERIMENT)
        tags = {
            "tier": tier,
            "type": "ablation" if "silver" in variant else "baseline",
            "variant": variant,
            "round": "R1",
            "language": "sl",
            "branch": git_branch() or "exp/silver-ner-slovenian",
            "base_commit": git_commit() or "unknown",
        }
        with mlflow_run(run_name=run_name, tags=tags):
            params: dict[str, Any] = {
                "backbone": cfg["backbone"]["model_name"],
                "variant": variant,
                "run_tag": run_tag,
                "seed": seed,
                "lr_encoder": lr_encoder,
                "max_steps": steps,
                "train_documents": len(train_docs),
                "train_windows": len(train_records),
                "shuffle_prompt_labels": bool(tr["shuffle_prompt_labels"]),
            }
            if dataset_hashes:
                params.update(dataset_hashes)
            log_params(params)
            for step_num, loss_val in losses:
                log_metrics({"train_loss": loss_val}, step=step_num)
            log_metrics(
                {
                    "picked_threshold": picked_threshold,
                    "val_strict_micro_f1_tuned": val_tuned_f1,
                    "val_relaxed_micro_f1_tuned": val_tuned_all["relaxed_micro_f1"],
                    "val_partial_micro_f1_tuned": val_tuned_all["partial_micro_f1"],
                    "val_strict_micro_f1_fixed05": val_fixed["strict_micro_f1"],
                    "val_rare_strict_f1_fixed05": val_fixed["rare_strict_f1"],
                    "peak_gpu_memory_gb": peak_mem_gb,
                    "wall_seconds": wall_seconds,
                }
            )
            log_artifact(summary_path)
            log_artifact(val_pred_path)
            if test_pred_path is not None:
                log_artifact(test_pred_path)

    return summary


# ===============================
# CLI
# ===============================


def get_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train SloBERTa GLiNER arms for silver-ner-slovenian")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to configs/gliner.yaml")
    parser.add_argument("--val-file", type=Path, default=DEFAULT_SUK_ROOT / "val.jsonl.gz", help="SUK val JSONL.GZ")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_SUK_ROOT / "test.jsonl.gz", help="SUK test JSONL.GZ")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sw = subparsers.add_parser("sweep", help="Sweep five encoder LRs on seed 0 (validation only, no test access)")
    sw.add_argument("--variant", type=str, required=True, help="Variant name")
    sw.add_argument("--train-file", type=Path, nargs="+", required=True, help="One or more training JSONL files")
    sw.add_argument("--output-dir", type=Path, required=True, help="Output folder for sweep results")
    sw.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")

    tr = subparsers.add_parser("train", help="Train one GLiNER arm and seed")
    tr.add_argument("--variant", type=str, required=True, help="Variant name")
    tr.add_argument("--train-file", type=Path, nargs="+", required=True, help="One or more training JSONL files")
    tr.add_argument("--output-dir", type=Path, required=True, help="Output folder for predictions")
    tr.add_argument("--seed", type=int, required=True, help="Random seed")
    tr.add_argument("--lr-encoder", type=float, default=None, help="Encoder learning rate")
    tr.add_argument("--run-tag", type=str, default="", help="Optional suffix distinguishing default-rate vs tuned fits")
    tr.add_argument("--max-steps", type=int, default=None, help="Override total optimizer steps")
    tr.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="MLflow tier tag")
    tr.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")

    sm = subparsers.add_parser("smoke", help="Quick 50-step RTX 4080 smoke check on 16 training items")
    sm.add_argument("--train-file", type=Path, default=DEFAULT_SUK_ROOT / "train.jsonl.gz", help="SUK train JSONL.GZ")
    sm.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "experiments" / "silver-ner-slovenian" / "interim" / "smoke",
        help="Directory where smoke summary.json is written",
    )

    return parser.parse_args()


def _load_many(paths: Sequence[Path]) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for path in paths:
        docs.extend(load_records_jsonl(path))
    return docs


def main(args: argparse.Namespace) -> None:
    """Dispatch CLI subcommands."""
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    val_docs = load_records_jsonl(args.val_file, only_parsed=False)

    if args.command == "sweep":
        train_docs = _load_many(args.train_file)
        hashes = {
            "val_sha256": file_sha256(args.val_file),
            "train_sha256": ",".join(file_sha256(p) for p in args.train_file),
        }
        results = []
        for lr in cfg["sweep"]["encoder_rates"]:
            res = train_gliner_arm(
                cfg=cfg,
                variant=args.variant,
                train_docs=train_docs,
                val_docs=val_docs,
                test_docs=None,
                output_dir=args.output_dir,
                seed=int(cfg["sweep"]["seed"]),
                lr_encoder=float(lr),
                run_tag=f"sweep-lr{lr:.0e}",
                tier="scratch",
                log_mlflow=not args.no_mlflow,
                dataset_hashes=hashes,
            )
            results.append(res)
            print(
                f"lr={lr:.1e} val_f1_tuned={res['val_strict_micro_f1_tuned']:.4f} peak_gb={res['peak_gpu_memory_gb']}"
            )
        best = max(results, key=lambda r: r["val_strict_micro_f1_tuned"])
        print(f"Selected best lr_encoder={best['lr_encoder']} (val_f1={best['val_strict_micro_f1_tuned']:.4f})")
        return

    if args.command == "train":
        train_docs = _load_many(args.train_file)
        test_docs = load_records_jsonl(args.test_file, only_parsed=False)
        lr = float(cfg["training"]["default_lr_encoder"] if args.lr_encoder is None else args.lr_encoder)
        hashes = {
            "val_sha256": file_sha256(args.val_file),
            "test_sha256": file_sha256(args.test_file),
            "train_sha256": ",".join(file_sha256(p) for p in args.train_file),
        }
        summary = train_gliner_arm(
            cfg=cfg,
            variant=args.variant,
            train_docs=train_docs,
            val_docs=val_docs,
            test_docs=test_docs,
            output_dir=args.output_dir,
            seed=args.seed,
            lr_encoder=lr,
            max_steps=args.max_steps,
            run_tag=args.run_tag,
            tier=args.tier,
            log_mlflow=not args.no_mlflow,
            dataset_hashes=hashes,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.command == "smoke":
        train_docs = [doc for doc in load_records_jsonl(args.train_file, only_parsed=False) if doc.get("spans")][:16]
        summary = train_gliner_arm(
            cfg=cfg,
            variant="smoke-sloberta",
            train_docs=train_docs,
            val_docs=train_docs,
            test_docs=None,
            output_dir=args.output_dir,
            seed=0,
            lr_encoder=float(cfg["training"]["default_lr_encoder"]),
            max_steps=50,
            tier="scratch",
            log_mlflow=False,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(get_args())
