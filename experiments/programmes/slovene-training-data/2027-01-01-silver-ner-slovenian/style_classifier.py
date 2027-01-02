"""Label-matched 5-fold style-separability classifiers (TF-IDF and SloBERTa) with native controls.

Evaluates how easily generated rare-label passages are distinguished from native SUK training
passages carrying the same target label (`MISC` or `DERIV-PER`), fitting TF-IDF strictly inside
each CV fold to prevent vocabulary leakage, and pairs BOTH TF-IDF and SloBERTa with a
native-vs-native random split control (expected ROC AUC near 0.50).

Args:
    --train-file: Locked SUK train JSONL.GZ (only source of native passages).
    --generated-file: One or more generated rare-label JSONL files.
    --output-json: Path to write per-label metrics, native controls, and top lexical features.
    --skip-neural: Skip fine-tuned SloBERTa 5-fold CV (fast lexical-only run).
    --require-full-counts: Fail if either rare label lacks its full matched count (170 DERIV-PER, 295 MISC).
    --tier: MLflow tier tag (`scratch` or `tracked`).
    --no-mlflow: Disable MLflow logging.
    --seed: Random seed for matching and CV splits (default: 13).

Example:
    uv run --group evaluation python style_classifier.py --train-file data/tasks/ner/suk/train.jsonl.gz --generated-file gen.jsonl --output-json style.json

"""

import argparse
import gzip
import json
import logging
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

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

RARE_LABELS = ("MISC", "DERIV-PER")
EXPECTED_MATCHED_PAIRS = {"MISC": 295, "DERIV-PER": 170}
N_FOLDS = 5
BOOTSTRAP_DRAWS = 2_000
DEFAULT_SEED = 13
SLOBERTA_MODEL = "EMBEDDIA/sloberta"
MLFLOW_EXPERIMENT = "slm4ie/silver-ner-slovenian"

# ===============================
# Pure evaluation helpers
# ===============================


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL or JSONL.GZ records from disk."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def bootstrap_auc_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    seed: int = DEFAULT_SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> tuple[float, float, float]:
    """Compute ROC AUC and 95% stratified document-bootstrap interval."""
    arr_y = np.asarray(y_true, dtype=int)
    arr_p = np.asarray(y_prob, dtype=float)
    point = float(roc_auc_score(arr_y, arr_p))

    rng = np.random.default_rng(seed)
    n = len(arr_y)
    samples: list[float] = []
    for _ in range(draws):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(arr_y[idx])) < 2:
            continue
        samples.append(float(roc_auc_score(arr_y[idx], arr_p[idx])))
    low, high = np.percentile(samples, [2.5, 97.5]) if samples else (point, point)
    return point, float(low), float(high)


def _build_tfidf_pipeline(seed: int) -> Pipeline:
    """Build an unfitted character + word TF-IDF logistic regression pipeline."""
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000, sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30_000, sublinear_tf=True
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("clf", LogisticRegression(max_iter=1_000, random_state=seed, C=1.0)),
        ]
    )


def evaluate_tfidf_cv(
    native_texts: Sequence[str],
    generated_texts: Sequence[str],
    seed: int = DEFAULT_SEED,
    n_folds: int = N_FOLDS,
) -> dict[str, Any]:
    """Run strictly in-fold 5-fold CV TF-IDF classification on matched native vs generated texts."""
    n_match = min(len(native_texts), len(generated_texts))
    if n_match < n_folds:
        raise ValueError(f"Need at least {n_folds} matched texts per class, got {n_match}")

    rng = random.Random(seed)
    nat_sample = rng.sample(list(native_texts), k=n_match)
    gen_sample = rng.sample(list(generated_texts), k=n_match)
    texts = nat_sample + gen_sample
    labels = np.array([0] * n_match + [1] * n_match, dtype=int)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(texts), dtype=float)
    for train_idx, val_idx in skf.split(texts, labels):
        pipe = _build_tfidf_pipeline(seed)
        pipe.fit([texts[i] for i in train_idx], labels[train_idx])
        oof_probs[val_idx] = pipe.predict_proba([texts[i] for i in val_idx])[:, 1]

    auc, ci_low, ci_high = bootstrap_auc_ci(labels, oof_probs, seed=seed)
    gen_probs = oof_probs[n_match:]
    synthetic_detected_rate = float(np.mean(gen_probs >= 0.5))

    full_pipe = _build_tfidf_pipeline(seed)
    full_pipe.fit(texts, labels)
    feature_names = full_pipe.named_steps["features"].get_feature_names_out()
    coefs = full_pipe.named_steps["clf"].coef_[0]
    top_synthetic = [str(feature_names[i]) for i in np.argsort(coefs)[-10:][::-1]]
    top_native = [str(feature_names[i]) for i in np.argsort(coefs)[:10]]

    return {
        "variant": "style-tfidf",
        "classifier": "tfidf-ngram",
        "matched_pairs": n_match,
        "roc_auc": round(auc, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "synthetic_detected_rate": round(synthetic_detected_rate, 4),
        "top_synthetic_features": top_synthetic,
        "top_native_features": top_native,
    }


def evaluate_native_control(
    native_texts: Sequence[str], seed: int = DEFAULT_SEED, n_folds: int = N_FOLDS
) -> dict[str, Any]:
    """Run TF-IDF native-vs-native random split control (expected ROC AUC near 0.50)."""
    rng = random.Random(seed)
    shuffled = list(native_texts)
    rng.shuffle(shuffled)
    half = len(shuffled) // 2
    result = evaluate_tfidf_cv(shuffled[:half], shuffled[half : 2 * half], seed=seed, n_folds=n_folds)
    result["variant"] = "style-tfidf-native-control"
    result["classifier"] = "tfidf-native-control"
    return result


def evaluate_sloberta_cv(
    native_texts: Sequence[str],
    generated_texts: Sequence[str],
    seed: int = DEFAULT_SEED,
    n_folds: int = N_FOLDS,
    epochs: int = 3,
    batch_size: int = 16,
    variant: str = "style-sloberta",
) -> dict[str, Any]:
    """Run 5-fold fine-tuned SloBERTa binary style classification on matched native vs generated texts."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from slm4ie.evaluation.gliner_training import prepare_backbone

    repo_root = Path(__file__).resolve().parents[4]
    local_model = prepare_backbone(
        {"backbones": {"sloberta": {"model": SLOBERTA_MODEL, "copy": "fast-tokenizer"}}},
        "sloberta",
        repo_root / "data" / "experiments" / "silver-ner-slovenian",
    )

    n_match = min(len(native_texts), len(generated_texts))
    rng = random.Random(seed)
    nat_sample = rng.sample(list(native_texts), k=n_match)
    gen_sample = rng.sample(list(generated_texts), k=n_match)
    texts = nat_sample + gen_sample
    labels = np.array([0] * n_match + [1] * n_match, dtype=int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(local_model)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(texts), dtype=float)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        torch.manual_seed(seed + fold_idx)
        model = AutoModelForSequenceClassification.from_pretrained(local_model, num_labels=2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

        tr_enc = tokenizer(
            [texts[i] for i in train_idx], truncation=True, max_length=256, padding=True, return_tensors="pt"
        )
        tr_ds = TensorDataset(
            tr_enc["input_ids"], tr_enc["attention_mask"], torch.tensor(labels[train_idx], dtype=torch.long)
        )
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

        model.train()
        for _ in range(epochs):
            for input_ids, attn_mask, y_batch in tr_loader:
                optimizer.zero_grad()
                out = model(
                    input_ids=input_ids.to(device), attention_mask=attn_mask.to(device), labels=y_batch.to(device)
                )
                out.loss.backward()
                optimizer.step()

        model.eval()
        va_enc = tokenizer(
            [texts[i] for i in val_idx], truncation=True, max_length=256, padding=True, return_tensors="pt"
        )
        va_ds = TensorDataset(va_enc["input_ids"], va_enc["attention_mask"])
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
        fold_probs: list[float] = []
        with torch.no_grad():
            for input_ids, attn_mask in va_loader:
                logits = model(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device)).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                fold_probs.extend(probs)
        oof_probs[val_idx] = np.asarray(fold_probs, dtype=float)

    auc, ci_low, ci_high = bootstrap_auc_ci(labels, oof_probs, seed=seed)
    return {
        "variant": variant,
        "classifier": "sloberta-native-control" if "control" in variant else "sloberta",
        "matched_pairs": n_match,
        "roc_auc": round(auc, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "synthetic_detected_rate": round(float(np.mean(oof_probs[n_match:] >= 0.5)), 4),
    }


def evaluate_sloberta_native_control(
    native_texts: Sequence[str],
    seed: int = DEFAULT_SEED,
    n_folds: int = N_FOLDS,
) -> dict[str, Any]:
    """Run fine-tuned SloBERTa on a random native-vs-native split control."""
    rng = random.Random(seed)
    shuffled = list(native_texts)
    rng.shuffle(shuffled)
    half = len(shuffled) // 2
    return evaluate_sloberta_cv(
        shuffled[:half],
        shuffled[half : 2 * half],
        seed=seed,
        n_folds=n_folds,
        variant="style-sloberta-native-control",
    )


def evaluate_style_separability(
    train_docs: Sequence[Mapping[str, Any]],
    generated_records: Sequence[Mapping[str, Any]],
    run_neural: bool = True,
    require_full_counts: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Run TF-IDF and optional SloBERTa style checks plus native controls per rare label."""
    results: dict[str, list[dict[str, Any]]] = {}
    for label in RARE_LABELS:
        native = [
            str(doc["text"]) for doc in train_docs if any(span["label"] == label for span in doc.get("spans") or [])
        ]
        generated = [str(rec["text"]) for rec in generated_records if rec.get("target_label") == label]
        if require_full_counts:
            needed = EXPECTED_MATCHED_PAIRS[label]
            if len(native) < needed or len(generated) < needed:
                raise RuntimeError(
                    f"Insufficient matched passages for {label}: native={len(native)}, generated={len(generated)}, need>={needed}"
                )
        if not generated:
            continue

        label_rows = [
            evaluate_tfidf_cv(native, generated, seed=seed),
            evaluate_native_control(native, seed=seed),
        ]
        if run_neural:
            label_rows.append(evaluate_sloberta_cv(native, generated, seed=seed))
            label_rows.append(evaluate_sloberta_native_control(native, seed=seed))
        results[label] = label_rows
    return results


# ===============================
# CLI
# ===============================


def get_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate style separability of generated rare-label passages")
    parser.add_argument("--train-file", type=Path, required=True, help="Locked SUK train JSONL.GZ")
    parser.add_argument("--generated-file", type=Path, nargs="+", required=True, help="Generated passage JSONL file(s)")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--skip-neural", action="store_true", help="Skip SloBERTa fine-tuning")
    parser.add_argument("--require-full-counts", action="store_true", help="Require full 170/295 matched pairs")
    parser.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="MLflow tier tag")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 13)")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run style separability evaluation, write JSON output, and log to MLflow."""
    train_docs = load_jsonl(args.train_file)
    generated: list[dict[str, Any]] = []
    for path in args.generated_file:
        generated.extend(load_jsonl(path))

    report = evaluate_style_separability(
        train_docs,
        generated,
        run_neural=not args.skip_neural,
        require_full_counts=args.require_full_counts,
        seed=args.seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_mlflow:
        ensure_experiment(MLFLOW_EXPERIMENT)
        for label, rows in report.items():
            for row in rows:
                tags = {
                    "tier": args.tier,
                    "type": "baseline",
                    "variant": row["variant"],
                    "round": "R1",
                    "language": "sl",
                    "branch": git_branch() or "exp/silver-ner-slovenian",
                    "base_commit": git_commit() or "unknown",
                }
                with mlflow_run(run_name=f"{row['variant']}-{label.lower()}", tags=tags):
                    log_params(
                        {
                            "target_label": label,
                            "classifier": row["classifier"],
                            "matched_pairs": row["matched_pairs"],
                            "seed": args.seed,
                            "train_sha256": file_sha256(args.train_file),
                        }
                    )
                    log_metrics(
                        {
                            "roc_auc": float(row["roc_auc"]),
                            "ci_low": float(row["ci_low"]),
                            "ci_high": float(row["ci_high"]),
                            "synthetic_detected_rate": float(row["synthetic_detected_rate"]),
                        }
                    )
                    log_artifact(args.output_json)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(get_args())
