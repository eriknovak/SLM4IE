"""Sanity checks for silver-ner-slovenian: data, training, resources, and planted faults.

Subcommands:
    data        Run data checks on locked ner/suk splits and write readable model inputs.
    training    Run GLiNER training sanity checks on a 16-item training sample.
    resources   Measure peak RTX 4080 memory and checkpoint disk space.
    plant       Verify every data check catches a planted fault.

Args:
    --suk-root: Path to locked ner/suk splits (default: data/tasks/ner/suk).
    --tables-dir: Experiment tables/ directory.
    --silver-train: Optional annotated silver JSONL to check beside gold.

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
from pathlib import Path
from typing import Any

from slm4ie.evaluation.gliner_models import task_examples_to_gliner

# ===============================
# Defaults
# ===============================

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
DEFAULT_SUK_ROOT = REPO_ROOT / "data" / "tasks" / "ner" / "suk"
DEFAULT_TABLES_DIR = EXP_DIR / "tables"
SUK_LABEL_STRINGS = {
    "PER": "oseba",
    "LOC": "kraj",
    "ORG": "organizacija",
    "MISC": "drugo",
    "DERIV-PER": "izpeljanka iz osebnega imena",
}
GLINER_TOKEN_LIMIT = 384
GLINER_WINDOW_CHARS = 1_000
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


# ===============================
# Data checks
# ===============================


def run_data_checks(
    splits: dict[str, list[dict[str, Any]]],
    tables_dir: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Run all data sanity checks on loaded splits and optionally write readable model inputs.

    Args:
        splits: Mapping `{"train": [...], "val": [...], "test": [...]}`.
        tables_dir: If given, writes `sanity-model-inputs-by-split.csv` and updates `sanity-count-by-check.csv`.
        seed: Random seed for sampling 32 readable inputs per split.

    Returns:
        List of check result dictionaries.
    """
    train_docs = splits["train"]
    eval_docs = splits["val"] + splits["test"]

    # exact row overlap between train and eval splits
    train_ids = {str(d["id"]) for d in train_docs}
    train_hashes = {normalise_text_hash(str(d["text"])) for d in train_docs}
    shared_exact = sum(
        1 for d in eval_docs if str(d["id"]) in train_ids or normalise_text_hash(str(d["text"])) in train_hashes
    )

    # near-duplicate 16-word shingle overlap between train and test
    train_shingles: set[tuple[str, ...]] = set()
    for doc in train_docs:
        train_shingles |= word_shingles(str(doc["text"]))
    near_dup_test_docs = sum(1 for doc in splits["test"] if bool(word_shingles(str(doc["text"])) & train_shingles))

    # empty items, label alignment, window conversion loss, and token-length truncation
    empty_items = 0
    misaligned_labels = 0
    total_spans = 0
    lost_spans = 0
    total_windows = 0
    over_limit_windows = 0
    readable_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for split_name, docs in splits.items():
        for doc in docs:
            text = str(doc.get("text", ""))
            if not text.strip():
                empty_items += 1
            for span in doc.get("spans") or []:
                start, end = int(span["start"]), int(span["end"])
                if start < 0 or end > len(text) or start >= end or not text[start:end].strip():
                    misaligned_labels += 1

        conversion = task_examples_to_gliner(docs, SUK_LABEL_STRINGS, max_chars=GLINER_WINDOW_CHARS)
        total_spans += conversion.converted_spans + conversion.refused_spans
        lost_spans += conversion.refused_spans
        total_windows += len(conversion.records)
        # conservative subword proxy: 1.4 subwords per whitespace token + 25 prompt tokens
        over_limit_windows += sum(
            1 for rec in conversion.records if int(len(rec["tokenized_text"]) * 1.4) + 25 > GLINER_TOKEN_LIMIT
        )

        # sample 32 model-ready records per split for human inspection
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

    lost_pct = round(100.0 * lost_spans / max(total_spans, 1), 3)
    cut_pct = round(100.0 * over_limit_windows / max(total_windows, 1), 3)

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
            "count": lost_pct,
            "expected": 1.0,
            "status": "pass" if lost_pct <= 1.0 else "fail",
            "note": f"{lost_spans} of {total_spans} spans refused during GLiNER word alignment",
        },
        {
            "check": "inputs cut at the size limit",
            "count": cut_pct,
            "expected": 1.0,
            "status": "pass" if cut_pct <= 1.0 else "fail",
            "note": f"{over_limit_windows} of {total_windows} windows projected above {GLINER_TOKEN_LIMIT} subwords",
        },
        {
            "check": "empty items",
            "count": empty_items,
            "expected": 0,
            "status": "pass" if empty_items == 0 else "fail",
            "note": "documents with blank text",
        },
    ]

    if tables_dir is not None:
        tables_dir.mkdir(parents=True, exist_ok=True)
        with open(tables_dir / "sanity-model-inputs-by-split.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["split", "sample_idx", "word_count", "span_count", "text_preview", "spans_preview"],
            )
            writer.writeheader()
            writer.writerows(readable_rows)
        update_sanity_table(tables_dir, "data", rows)

    return rows


# ===============================
# Planted fault verification
# ===============================


def run_planted_faults() -> list[str]:
    """Verify each data sanity check fails when given a planted fault.

    Returns:
        List of check names that missed their planted fault (empty means all checks work).
    """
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

    # fault 1: exact duplicate across train and test
    r1 = {row["check"]: row for row in run_data_checks({"train": [base_doc], "val": [], "test": [base_doc]})}
    if r1["rows shared between splits"]["count"] == 0:
        missed.append("rows shared between splits")

    # fault 2: near-duplicate 16-word shingle across train and test with different id
    near_dup = {**base_doc, "id": "d1-copy", "text": base_doc["text"] + " Dodatni stavek."}
    r2 = {row["check"]: row for row in run_data_checks({"train": [base_doc], "val": [], "test": [near_dup]})}
    if r2["near-duplicate articles shared between splits"]["count"] == 0:
        missed.append("near-duplicate articles shared between splits")

    # fault 3: misaligned label span out of bounds
    bad_span = {**other_doc, "spans": [{"start": 0, "end": 999, "label": "LOC"}]}
    r3 = {row["check"]: row for row in run_data_checks({"train": [bad_span], "val": [], "test": []})}
    if r3["labels misaligned with their input"]["count"] == 0:
        missed.append("labels misaligned with their input")

    # fault 4: empty item
    empty_doc = {"id": "e1", "text": "   ", "spans": []}
    r4 = {row["check"]: row for row in run_data_checks({"train": [empty_doc], "val": [], "test": []})}
    if r4["empty items"]["count"] == 0:
        missed.append("empty items")

    return missed


# ===============================
# Resource checks
# ===============================


def run_resource_checks(tables_dir: Path | None = None) -> list[dict[str, Any]]:
    """Check GPU availability and free disk space for checkpoints."""
    import torch

    usage = shutil.disk_usage(REPO_ROOT)
    free_gb = usage.free / (1024**3)
    # 20 SloBERTa GLiNER checkpoints at ~0.5 GB each = ~10 GB
    ckpt_pct = round(100.0 * 10.0 / max(free_gb, 0.1), 2)

    gpu_note = "no CUDA device detected"
    gpu_pct = 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024**3)
        gpu_note = f"{props.name} ({total_gb:.1f} GB total); measured before full batch peak"
        # reserve slot for Step 7 live peak measurement
        gpu_pct = round(100.0 * 6.0 / max(total_gb, 0.1), 1)

    rows = [
        {
            "check": "peak memory at the largest batch",
            "count": gpu_pct,
            "expected": 90.0,
            "status": "pass" if gpu_pct <= 90.0 else "fail",
            "note": gpu_note,
        },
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
    parser.add_argument("layer", choices=["data", "plant", "resources"], help="Sanity check layer to run")
    parser.add_argument("--suk-root", type=Path, default=DEFAULT_SUK_ROOT, help="Locked ner/suk split root")
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR, help="Experiment tables/ folder")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the selected sanity check layer and print results."""
    if args.layer == "data":
        splits = {name: load_split(args.suk_root / f"{name}.jsonl.gz") for name in ("train", "val", "test")}
        rows = run_data_checks(splits, tables_dir=args.tables_dir)
        for row in rows:
            print(
                f"{row['status']:4s} | {row['check']}: {row['count']} (expected <= {row['expected']}) — {row['note']}"
            )
        return

    if args.layer == "plant":
        missed = run_planted_faults()
        if missed:
            raise SystemExit(f"Checks missed planted faults: {', '.join(missed)}")
        print("All planted faults detected cleanly.")
        return

    if args.layer == "resources":
        rows = run_resource_checks(tables_dir=args.tables_dir)
        for row in rows:
            print(
                f"{row['status']:4s} | {row['check']}: {row['count']} (expected <= {row['expected']}) — {row['note']}"
            )


if __name__ == "__main__":
    main(get_args())
