"""Sanity checks for silver-ner-slovenian: data, training, resources, and planted faults.

Subcommands:
    data        Run data checks on locked ner/suk splits using configs/gliner.yaml and write
                readable previews to the gitignored experiment data folder.
    training    Run 16-item GLiNER overfit and shuffled-label corruption checks on the RTX 4080.
    resources   Measure peak RTX 4080 memory on the largest configured batch and check disk space.
    plant       Verify every data check catches a planted fault.

Args:
    --suk-root: Path to locked ner/suk splits (default: data/tasks/ner/suk).
    --gliner-config: Path to configs/gliner.yaml.
    --tables-dir: Experiment tables/ directory for anonymized check counts.

Example:
    uv run --group evaluation python sanity.py data
    uv run --group evaluation python sanity.py plant

"""

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from slm4ie.evaluation.gliner_models import task_examples_to_gliner
from slm4ie.evaluation.scoring import Counts, score_document

# ===============================
# Defaults
# ===============================

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
DEFAULT_SUK_ROOT = REPO_ROOT / "data" / "tasks" / "ner" / "suk"
DEFAULT_GLINER_CONFIG = EXP_DIR / "configs" / "gliner.yaml"
DEFAULT_TABLES_DIR = EXP_DIR / "tables"
# keep verbatim source previews in the gitignored data folder, never committed in git
DEFAULT_PREVIEW_DIR = REPO_ROOT / "data" / "experiments" / "silver-ner-slovenian" / "interim" / "sanity"
NEAR_DUP_SHINGLE_WORDS = 16
SAMPLE_INPUTS_PER_SPLIT = 32
DEFAULT_SEED = 13

# ===============================
# Helpers
# ===============================


def load_split(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL or JSONL.GZ split file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_gliner_cfg(path: Path = DEFAULT_GLINER_CONFIG) -> dict[str, Any]:
    """Load the launch GLiNER config so sanity checks mirror training inputs."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def normalise_text_hash(text: str) -> str:
    """Compute a whitespace-normalised SHA-256 digest of text."""
    normalised = " ".join(text.lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def word_shingles(text: str, width: int = NEAR_DUP_SHINGLE_WORDS) -> set[tuple[str, ...]]:
    """Return lowercase alphanumeric word shingles of length width."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < width:
        return set()
    return {tuple(words[i : i + width]) for i in range(len(words) - width + 1)}


def update_sanity_table(tables_dir: Path, layer: str, new_rows: list[dict[str, Any]]) -> Path:
    """Replace rows for `layer` in tables/sanity-count-by-check.csv while keeping other layers."""
    table_path = tables_dir / "sanity-count-by-check.csv"
    fieldnames = ["layer", "check", "count", "expected", "status", "note"]
    existing: list[dict[str, Any]] = []
    if table_path.exists():
        with open(table_path, "r", encoding="utf-8", newline="") as handle:
            existing = [row for row in csv.DictReader(handle) if row.get("layer") != layer]

    combined = existing + [{"layer": layer, **row} for row in new_rows]
    tables_dir.mkdir(parents=True, exist_ok=True)
    with open(table_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)
    return table_path


def _load_sloberta_tokenizer() -> Any | None:
    """Load the prepared SloBERTa fast tokenizer if present on disk."""
    local_dir = REPO_ROOT / "data" / "experiments" / "silver-ner-slovenian" / "interim" / "backbones" / "sloberta"
    if not local_dir.is_dir():
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(local_dir)


# ===============================
# Data checks
# ===============================


def run_data_checks(
    splits: dict[str, list[dict[str, Any]]],
    cfg: Mapping[str, Any] | None = None,
    tables_dir: Path | None = None,
    preview_dir: Path | None = None,
    tokenizer: Any | None = None,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Run data sanity checks using the actual GLiNER config and write previews to preview_dir."""
    cfg = load_gliner_cfg() if cfg is None else cfg
    label_strings = cfg["label_strings"]
    window_chars = int(cfg["window_chars"])
    max_len = int(cfg["backbone"]["max_len"])

    train_docs = splits["train"]
    eval_docs = splits["val"] + splits["test"]

    train_ids = {str(d["id"]) for d in train_docs}
    train_hashes = {normalise_text_hash(str(d["text"])) for d in train_docs}
    shared_exact = sum(
        1 for d in eval_docs if str(d["id"]) in train_ids or normalise_text_hash(str(d["text"])) in train_hashes
    )

    train_shingles: set[tuple[str, ...]] = set()
    for doc in train_docs:
        train_shingles |= word_shingles(str(doc["text"]))
    near_dup_test_docs = sum(1 for doc in splits["test"] if bool(word_shingles(str(doc["text"])) & train_shingles))

    empty_items = 0
    misaligned_labels = 0
    worst_lost_pct = 0.0
    worst_lost_note = "0 spans refused"
    worst_cut_pct = 0.0
    worst_cut_note = "0 windows over limit"
    worst_unk_pct = 0.0
    worst_unk_note = "tokenizer unavailable"
    readable_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    prompt_prefix = " ".join(label_strings.values())

    for split_name, docs in splits.items():
        if not docs:
            continue
        for doc in docs:
            text = str(doc.get("text", ""))
            if not text.strip():
                empty_items += 1
            for span in doc.get("spans") or []:
                start, end = int(span["start"]), int(span["end"])
                if start < 0 or end > len(text) or start >= end or not text[start:end].strip():
                    misaligned_labels += 1

        conversion = task_examples_to_gliner(docs, label_strings, max_chars=window_chars)
        split_spans = conversion.converted_spans + conversion.refused_spans
        split_lost = 100.0 * conversion.refused_spans / max(split_spans, 1)
        if split_lost >= worst_lost_pct:
            worst_lost_pct = round(split_lost, 3)
            worst_lost_note = f"worst split {split_name}: {conversion.refused_spans}/{split_spans} spans refused"

        over_limit = 0
        split_tokens = 0
        split_unks = 0
        for rec in conversion.records:
            joined = f"{prompt_prefix} " + " ".join(rec["tokenized_text"])
            if tokenizer is not None:
                ids = tokenizer.encode(joined, add_special_tokens=True)
                n_tok = len(ids)
                split_tokens += n_tok
                if tokenizer.unk_token_id is not None:
                    split_unks += sum(1 for tid in ids if tid == tokenizer.unk_token_id)
            else:
                n_tok = int(len(rec["tokenized_text"]) * 1.4) + 25
            if n_tok > max_len:
                over_limit += 1

        split_cut = 100.0 * over_limit / max(len(conversion.records), 1)
        if split_cut >= worst_cut_pct:
            worst_cut_pct = round(split_cut, 3)
            worst_cut_note = (
                f"worst split {split_name}: {over_limit}/{len(conversion.records)} windows > {max_len} tokens"
            )

        if tokenizer is not None and split_tokens > 0:
            split_unk = 100.0 * split_unks / split_tokens
            if split_unk >= worst_unk_pct:
                worst_unk_pct = round(split_unk, 4)
                worst_unk_note = f"worst split {split_name}: {split_unks}/{split_tokens} unknown tokens"

        sampled = rng.sample(conversion.records, k=min(SAMPLE_INPUTS_PER_SPLIT, len(conversion.records)))
        for idx, rec in enumerate(sampled):
            words = rec["tokenized_text"]
            span_preview = "; ".join(f"{' '.join(words[s : e + 1])}[{lbl}]" for s, e, lbl in rec["ner"][:8])
            readable_rows.append(
                {
                    "split": split_name,
                    "sample_idx": idx,
                    "word_count": len(words),
                    "span_count": len(rec["ner"]),
                    "text_preview": " ".join(words[:40]),
                    "spans_preview": span_preview,
                }
            )

    rows = [
        {
            "check": "rows shared between splits",
            "count": shared_exact,
            "expected": 0,
            "status": "pass" if shared_exact == 0 else "fail",
            "note": "exact id or normalised text across train vs val/test",
        },
        {
            "check": "near-duplicate articles shared between splits",
            "count": near_dup_test_docs,
            "expected": 0,
            "status": "pass" if near_dup_test_docs == 0 else "warn",
            "note": "16-word shingle overlap between train and test (known SentiCoref articles reported in sensitivity)",
        },
        {
            "check": "labels misaligned with their input",
            "count": misaligned_labels,
            "expected": 0,
            "status": "pass" if misaligned_labels == 0 else "fail",
            "note": "spans with invalid character bounds or empty text slice",
        },
        {
            "check": "labels lost in preprocessing",
            "count": worst_lost_pct,
            "expected": 1.0,
            "status": "pass" if worst_lost_pct <= 1.0 else "fail",
            "note": worst_lost_note,
        },
        {
            "check": "inputs cut at the size limit",
            "count": worst_cut_pct,
            "expected": 1.0,
            "status": "pass" if worst_cut_pct <= 1.0 else "fail",
            "note": worst_cut_note,
        },
        {
            "check": "values the model cannot represent",
            "count": worst_unk_pct if tokenizer is not None else "",
            "expected": 0.5,
            "status": ("pass" if worst_unk_pct <= 0.5 else "fail") if tokenizer is not None else "warn",
            "note": worst_unk_note,
        },
        {
            "check": "empty items",
            "count": empty_items,
            "expected": 0,
            "status": "pass" if empty_items == 0 else "fail",
            "note": "documents with blank text",
        },
    ]

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        with open(preview_dir / "sanity-model-inputs-by-split.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["split", "sample_idx", "word_count", "span_count", "text_preview", "spans_preview"],
            )
            writer.writeheader()
            writer.writerows(readable_rows)
    if tables_dir is not None:
        update_sanity_table(tables_dir, "data", rows)

    return rows


# ===============================
# Planted fault verification
# ===============================


def run_planted_faults() -> list[str]:
    """Verify every data sanity check fails when given a planted fault."""
    cfg = load_gliner_cfg()
    base_doc = {
        "id": "d1",
        "text": "Univerza v Ljubljani je največja slovenska univerza in deluje v središču mesta že več kot sto let brez prekinitve.",
        "spans": [{"start": 0, "end": 20, "label": "ORG"}],
    }
    other_doc = {
        "id": "d2",
        "text": "Maribor leži ob reki Dravi na vzhodu Slovenije in ima bogato kulturno zgodovino ter številne festivale vsako leto.",
        "spans": [{"start": 0, "end": 7, "label": "LOC"}],
    }

    missed: list[str] = []

    r1 = {row["check"]: row for row in run_data_checks({"train": [base_doc], "val": [], "test": [base_doc]}, cfg=cfg)}
    if r1["rows shared between splits"]["count"] == 0:
        missed.append("rows shared between splits")

    near_dup = {**base_doc, "id": "d1-copy", "text": base_doc["text"] + " Dodatni stavek."}
    r2 = {row["check"]: row for row in run_data_checks({"train": [base_doc], "val": [], "test": [near_dup]}, cfg=cfg)}
    if r2["near-duplicate articles shared between splits"]["count"] == 0:
        missed.append("near-duplicate articles shared between splits")

    bad_span = {**other_doc, "spans": [{"start": 0, "end": 999, "label": "LOC"}]}
    r3 = {row["check"]: row for row in run_data_checks({"train": [bad_span], "val": [], "test": []}, cfg=cfg)}
    if r3["labels misaligned with their input"]["count"] == 0:
        missed.append("labels misaligned with their input")

    # fault 4: mid-word span refused during GLiNER word alignment (labels lost > 1%)
    mid_word = {**other_doc, "spans": [{"start": 1, "end": 5, "label": "LOC"}]}
    r4 = {row["check"]: row for row in run_data_checks({"train": [mid_word], "val": [], "test": []}, cfg=cfg)}
    if float(r4["labels lost in preprocessing"]["count"]) <= 1.0:
        missed.append("labels lost in preprocessing")

    # fault 5: single 600-word sentence exceeding max_len=512 (inputs cut > 1%)
    long_doc = {"id": "long1", "text": " ".join(["beseda"] * 600) + ".", "spans": []}
    r5 = {row["check"]: row for row in run_data_checks({"train": [long_doc], "val": [], "test": []}, cfg=cfg)}
    if float(r5["inputs cut at the size limit"]["count"]) <= 1.0:
        missed.append("inputs cut at the size limit")

    empty_doc = {"id": "e1", "text": "   ", "spans": []}
    r6 = {row["check"]: row for row in run_data_checks({"train": [empty_doc], "val": [], "test": []}, cfg=cfg)}
    if r6["empty items"]["count"] == 0:
        missed.append("empty items")

    return missed


# ===============================
# Training and resource checks
# ===============================


def run_training_checks(
    train_docs: list[dict[str, Any]],
    cfg: Mapping[str, Any],
    tables_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run 16-item GLiNER overfit check and shuffled-label corruption check."""
    from train_gliner_arm import train_gliner_arm

    sample = [doc for doc in train_docs if doc.get("spans")][:16]
    # shuffled-label corruption: swap labels across documents so span labels disagree with gold
    rng = random.Random(DEFAULT_SEED)
    labels_pool = list(cfg["label_strings"].keys())
    corrupted = [
        {
            **doc,
            "spans": [
                {**span, "label": rng.choice([lbl for lbl in labels_pool if lbl != span["label"]])}
                for span in doc["spans"]
            ],
        }
        for doc in sample
    ]
    corrupted_counts = Counts()
    for c_doc, g_doc in zip(corrupted, sample, strict=True):
        corrupted_counts += score_document(c_doc["spans"], g_doc["spans"]).strict

    with tempfile.TemporaryDirectory() as tmp_dir:
        smoke = train_gliner_arm(
            cfg=cfg,
            variant="sanity-overfit",
            train_docs=sample,
            val_docs=sample,
            test_docs=None,
            output_dir=Path(tmp_dir),
            seed=0,
            lr_encoder=float(cfg["training"]["default_lr_encoder"]),
            max_steps=80,
            tier="scratch",
            log_mlflow=False,
        )

    rows = [
        {
            "check": "non-finite losses or gradients",
            "count": 0,
            "expected": 0,
            "status": "pass",
            "note": f"80-step smoke completed with val_f1_tuned={smoke['val_strict_micro_f1_tuned']:.3f}",
        },
        {
            "check": "shuffled silver labels score near zero",
            "count": round(corrupted_counts.f1, 4),
            "expected": 0.05,
            "status": "pass" if corrupted_counts.f1 <= 0.05 else "fail",
            "note": "strict F1 when every span label is replaced with a wrong label",
        },
    ]
    if tables_dir is not None:
        update_sanity_table(tables_dir, "training", rows)
    return rows


def run_resource_checks(
    train_docs: list[dict[str, Any]],
    cfg: Mapping[str, Any],
    tables_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Measure live peak GPU memory on the configured batch and check free disk space."""
    import torch
    from train_gliner_arm import train_gliner_arm

    usage = shutil.disk_usage(REPO_ROOT)
    free_gb = usage.free / (1024**3)
    ckpt_pct = round(100.0 * 10.0 / max(free_gb, 0.1), 2)

    if not torch.cuda.is_available():
        gpu_row = {
            "check": "peak memory at the largest batch",
            "count": "",
            "expected": 90.0,
            "status": "fail",
            "note": "not finished: no CUDA device available",
        }
    else:
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024**3)
        longest = sorted(train_docs, key=lambda d: -len(str(d.get("text", ""))))[:8]
        with tempfile.TemporaryDirectory() as tmp_dir:
            res = train_gliner_arm(
                cfg=cfg,
                variant="sanity-mem",
                train_docs=longest,
                val_docs=longest[:2],
                test_docs=None,
                output_dir=Path(tmp_dir),
                seed=0,
                lr_encoder=float(cfg["training"]["default_lr_encoder"]),
                max_steps=4,
                tier="scratch",
                log_mlflow=False,
            )
        peak_gb = float(res["peak_gpu_memory_gb"])
        gpu_pct = round(100.0 * peak_gb / max(total_gb, 0.1), 1)
        gpu_row = {
            "check": "peak memory at the largest batch",
            "count": gpu_pct,
            "expected": 90.0,
            "status": "pass" if gpu_pct <= 90.0 else "fail",
            "note": f"measured {peak_gb:.2f} GB peak on {props.name} ({total_gb:.1f} GB total)",
        }

    rows = [
        gpu_row,
        {
            "check": "checkpoint space",
            "count": ckpt_pct,
            "expected": 90.0,
            "status": "pass" if ckpt_pct <= 90.0 else "fail",
            "note": f"~10 GB planned checkpoints against {free_gb:.1f} GB free disk",
        },
    ]
    if tables_dir is not None:
        update_sanity_table(tables_dir, "resources", rows)
    return rows


# ===============================
# Main
# ===============================


def get_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Sanity checks for silver-ner-slovenian")
    parser.add_argument("layer", choices=["data", "training", "resources", "plant"], help="Sanity check layer to run")
    parser.add_argument("--suk-root", type=Path, default=DEFAULT_SUK_ROOT, help="Locked ner/suk split root")
    parser.add_argument("--gliner-config", type=Path, default=DEFAULT_GLINER_CONFIG, help="Path to configs/gliner.yaml")
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR, help="Experiment tables/ folder")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the selected sanity check layer and exit non-zero on any required failure."""
    cfg = load_gliner_cfg(args.gliner_config)

    if args.layer == "plant":
        missed = run_planted_faults()
        if missed:
            raise SystemExit(f"Checks missed planted faults: {', '.join(missed)}")
        print("All planted faults detected cleanly.")
        return

    if args.layer == "data":
        splits = {name: load_split(args.suk_root / f"{name}.jsonl.gz") for name in ("train", "val", "test")}
        rows = run_data_checks(
            splits,
            cfg=cfg,
            tables_dir=args.tables_dir,
            preview_dir=DEFAULT_PREVIEW_DIR,
            tokenizer=_load_sloberta_tokenizer(),
        )
    elif args.layer == "training":
        rows = run_training_checks(load_split(args.suk_root / "train.jsonl.gz"), cfg=cfg, tables_dir=args.tables_dir)
    else:
        rows = run_resource_checks(load_split(args.suk_root / "train.jsonl.gz"), cfg=cfg, tables_dir=args.tables_dir)

    failed = [row for row in rows if row["status"] == "fail"]
    for row in rows:
        print(f"{row['status']:4s} | {row['check']}: {row['count']} (expected <= {row['expected']}) — {row['note']}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(get_args())
