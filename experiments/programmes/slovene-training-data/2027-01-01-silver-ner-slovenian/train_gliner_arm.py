"""Train and evaluate SloBERTa GLiNER arms at fixed optimizer steps with shuffled prompt labels.

Subcommands:
    sweep   Rank five encoder learning rates on SUK validation for one training file (seed 0).
    train   Train one SloBERTa GLiNER arm and seed, save floor-0.05 predictions, and log to MLflow.
    smoke   Run a 16-item overfit and 50-step finite-gradient check on the RTX 4080.

Args:
    --config: Path to configs/gliner.yaml.
    --variant: Variant name declared in variants.yaml (e.g. gliner-gold, gliner-silver-annotated).
    --train-file: JSONL or JSONL.GZ training documents (gold, annotated silver, or combined).
    --val-file: Locked SUK validation JSONL.GZ.
    --test-file: Locked SUK test JSONL.GZ.
    --output-dir: Directory for checkpoints and saved predictions.
    --seed: Random seed (1-5 primary, 6-10 gold control).
    --lr-encoder: Encoder learning rate (defaults to config default_lr_encoder).
    --tier: MLflow tier tag (`scratch` or `tracked`).

Example:
    uv run --group evaluation python train_gliner_arm.py smoke --train-file data/tasks/ner/suk/train.jsonl.gz

"""

import argparse
import gzip
import json
import logging
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from slm4ie.evaluation.gliner_models import GlinerRecord, predict_documents, task_examples_to_gliner
from slm4ie.evaluation.gliner_training import prepare_backbone, train_model
from slm4ie.evaluation.scoring import Counts, score_document
from slm4ie.utils.mlflow import ensure_experiment, log_artifact, log_metrics, log_params, mlflow_run, set_tags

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
    """Convert documents to GLiNER records and optionally shuffle each record's prompt labels.

    Args:
        docs: Task-schema NER documents.
        label_strings: Mapping from canonical label tag to Slovene prompt string.
        window_chars: Maximum sentence-window length in characters.
        seed: Random seed for reproducible per-record label shuffling and record ordering.
        shuffle_labels: Whether to shuffle `ner_labels` per record to prevent positional overfitting.

    Returns:
        List of GLiNER training records ready for GLiNER Trainer.
    """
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
    """Select the confidence threshold maximizing strict micro span F1 on validation.

    Args:
        predictions_by_doc: Predicted spans per document carrying `start`, `end`, `label`, `score`.
        gold_docs: Gold documents aligned by position.
        grid: Candidate threshold values in (0, 1).

    Returns:
        Tuple of (best_threshold, best_strict_micro_f1).
    """
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in grid:
        pooled = Counts()
        for preds, gold in zip(predictions_by_doc, gold_docs, strict=True):
            kept = [span for span in preds if float(span.get("score", 1.0)) >= threshold]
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
    """Compute strict micro F1 and pooled rare-label (MISC + DERIV-PER) strict F1 at threshold."""
    pooled_all = Counts()
    pooled_rare = Counts()
    for preds, gold in zip(predictions_by_doc, gold_docs, strict=True):
        kept = [span for span in preds if float(span.get("score", 1.0)) >= threshold]
        doc_score = score_document(kept, gold.get("spans") or [])
        pooled_all += doc_score.strict
        for rare in ("MISC", "DERIV-PER"):
            if rare in doc_score.by_label:
                pooled_rare += doc_score.by_label[rare]
    return {
        "strict_micro_f1": pooled_all.f1,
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
    test_docs: Sequence[Mapping[str, Any]],
    output_dir: Path,
    seed: int,
    lr_encoder: float,
    max_steps: int | None = None,
    tier: str = "scratch",
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train one SloBERTa GLiNER fit at fixed optimizer steps and save floor-0.05 predictions.

    Args:
        cfg: Parsed configs/gliner.yaml dictionary.
        variant: Variant name declared in variants.yaml.
        train_docs: Training documents (gold, annotated silver, or combined).
        val_docs: Locked SUK validation documents.
        test_docs: Locked SUK test documents.
        output_dir: Folder for saved predictions and model weights.
        seed: Random seed.
        lr_encoder: Encoder learning rate.
        max_steps: Override total optimizer steps (defaults to cfg["training"]["max_steps"]).
        tier: MLflow tier tag (`scratch` or `tracked`).
        log_mlflow: Whether to log parameters, metrics, and prediction artifacts to MLflow.

    Returns:
        Summary dictionary with validation scores, picked threshold, peak GPU memory, and wall time.
    """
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
    run_dir = output_dir / f"{variant}-seed{seed}"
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
    losses = [float(entry["loss"]) for entry in history if "loss" in entry]
    if any(not np.isfinite(val) for val in losses):
        raise RuntimeError(f"Non-finite training loss detected in {variant} seed {seed}: {losses}")

    wall_seconds = time.perf_counter() - start_time
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    # predict validation and test splits down to prediction_floor so both thresholds are reproducible
    model.eval()
    floor = float(cfg["prediction_floor"])
    val_out = predict_documents(
        model, val_docs, label_strings=label_strings, threshold=floor, batch_size=8, max_chars=window_chars
    )
    test_out = predict_documents(
        model, test_docs, label_strings=label_strings, threshold=floor, batch_size=8, max_chars=window_chars
    )
    val_preds = val_out.spans
    test_preds = test_out.spans

    picked_threshold, val_tuned_f1 = pick_best_threshold(val_preds, val_docs)
    val_fixed = score_predictions_at_threshold(val_preds, val_docs, threshold=float(cfg["default_threshold"]))

    val_pred_path = run_dir / "val_predictions.jsonl"
    test_pred_path = run_dir / "test_predictions.jsonl"
    for path, docs, preds in ((val_pred_path, val_docs, val_preds), (test_pred_path, test_docs, test_preds)):
        with open(path, "w", encoding="utf-8") as handle:
            for doc, spans in zip(docs, preds, strict=True):
                handle.write(json.dumps({"id": doc["id"], "spans": spans}, ensure_ascii=False) + "\n")

    summary = {
        "variant": variant,
        "seed": seed,
        "lr_encoder": float(lr_encoder),
        "max_steps": steps,
        "train_documents": len(train_docs),
        "train_windows": len(train_records),
        "picked_threshold": picked_threshold,
        "val_strict_micro_f1_tuned": val_tuned_f1,
        "val_strict_micro_f1_fixed05": val_fixed["strict_micro_f1"],
        "val_rare_strict_f1_fixed05": val_fixed["rare_strict_f1"],
        "peak_gpu_memory_gb": round(peak_mem_gb, 3),
        "wall_seconds": round(wall_seconds, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if log_mlflow:
        ensure_experiment(MLFLOW_EXPERIMENT)
        with mlflow_run(experiment_name=MLFLOW_EXPERIMENT, run_name=f"{variant}-seed{seed}"):
            set_tags(
                {
                    "tier": tier,
                    "type": "ablation" if "silver" in variant else "baseline",
                    "variant": variant,
                    "round": "R1",
                    "language": "sl",
                    "branch": "exp/silver-ner-slovenian",
                }
            )
            log_params(
                {
                    "backbone": cfg["backbone"]["model_name"],
                    "variant": variant,
                    "seed": seed,
                    "lr_encoder": lr_encoder,
                    "max_steps": steps,
                    "train_documents": len(train_docs),
                    "train_windows": len(train_records),
                    "shuffle_prompt_labels": bool(tr["shuffle_prompt_labels"]),
                }
            )
            log_metrics(
                {
                    "picked_threshold": picked_threshold,
                    "val_strict_micro_f1_tuned": val_tuned_f1,
                    "val_strict_micro_f1_fixed05": val_fixed["strict_micro_f1"],
                    "val_rare_strict_f1_fixed05": val_fixed["rare_strict_f1"],
                    "peak_gpu_memory_gb": peak_mem_gb,
                    "wall_seconds": wall_seconds,
                }
            )
            log_artifact(val_pred_path)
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

    sw = subparsers.add_parser("sweep", help="Sweep five encoder LRs on seed 0")
    sw.add_argument("--variant", type=str, required=True, help="Variant name")
    sw.add_argument("--train-file", type=Path, nargs="+", required=True, help="One or more training JSONL files")
    sw.add_argument("--output-dir", type=Path, required=True, help="Output folder for sweep results")

    tr = subparsers.add_parser("train", help="Train one GLiNER arm and seed")
    tr.add_argument("--variant", type=str, required=True, help="Variant name")
    tr.add_argument("--train-file", type=Path, nargs="+", required=True, help="One or more training JSONL files")
    tr.add_argument("--output-dir", type=Path, required=True, help="Output folder for predictions")
    tr.add_argument("--seed", type=int, required=True, help="Random seed")
    tr.add_argument("--lr-encoder", type=float, default=None, help="Encoder learning rate")
    tr.add_argument("--max-steps", type=int, default=None, help="Override total optimizer steps")
    tr.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="MLflow tier tag")
    tr.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")

    sm = subparsers.add_parser("smoke", help="Quick 50-step RTX 4080 smoke check on 16 training items")
    sm.add_argument("--train-file", type=Path, default=DEFAULT_SUK_ROOT / "train.jsonl.gz", help="SUK train JSONL.GZ")
    sm.add_argument("--output-dir", type=Path, default=EXP_DIR / "tables", help="Directory for smoke summary")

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
    test_docs = load_records_jsonl(args.test_file, only_parsed=False)

    if args.command == "sweep":
        train_docs = _load_many(args.train_file)
        results = []
        for lr in cfg["sweep"]["encoder_rates"]:
            res = train_gliner_arm(
                cfg=cfg,
                variant=f"{args.variant}-lr{lr:.0e}",
                train_docs=train_docs,
                val_docs=val_docs,
                test_docs=test_docs[:1],
                output_dir=args.output_dir,
                seed=int(cfg["sweep"]["seed"]),
                lr_encoder=float(lr),
                tier="scratch",
                log_mlflow=False,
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
        lr = float(cfg["training"]["default_lr_encoder"] if args.lr_encoder is None else args.lr_encoder)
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
            tier=args.tier,
            log_mlflow=not args.no_mlflow,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.command == "smoke":
        train_docs = [doc for doc in load_records_jsonl(args.train_file, only_parsed=False) if doc.get("spans")][:16]
        with tempfile.TemporaryDirectory() as tmp_out:
            summary = train_gliner_arm(
                cfg=cfg,
                variant="smoke-sloberta",
                train_docs=train_docs,
                val_docs=train_docs,
                test_docs=train_docs[:4],
                output_dir=Path(tmp_out),
                seed=0,
                lr_encoder=float(cfg["training"]["default_lr_encoder"]),
                max_steps=50,
                tier="scratch",
                log_mlflow=False,
            )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(get_args())
