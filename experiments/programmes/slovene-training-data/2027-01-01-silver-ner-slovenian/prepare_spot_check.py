"""Prepare the 20 native domain spot-check passages and dataset statistics tables.

Draws 10 native Slovene medical passages from curated `povejmo_vemo_med` and
10 native Slovene scientific passages from curated `kas` (each 100 to 250 words
of clean body prose, deterministic seed 13), writes them to
`data/experiments/silver-ner-slovenian/final/spot-check-passages/passages.jsonl`,
and writes the dataset summary, fields, and statistics CSVs for `suk` and
`spot-check-passages`.

Args:
    --curated-root: Root folder of stage 06_sentence_dedup (default: data/curated/06_sentence_dedup).
    --suk-root: Root folder of locked ner/suk splits (default: data/tasks/ner/suk).
    --output-dir: Output folder for spot-check passages.
    --tables-dir: Experiment tables/ folder.
    --seed: Random seed for passage selection (default: 13).

Example:
    uv run --group evaluation python prepare_spot_check.py

"""

import argparse
import csv
import gzip
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

# ===============================
# Defaults
# ===============================

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
DEFAULT_CURATED_ROOT = REPO_ROOT / "data" / "curated" / "06_sentence_dedup"
DEFAULT_SUK_ROOT = REPO_ROOT / "data" / "tasks" / "ner" / "suk"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "experiments" / "silver-ner-slovenian" / "final" / "spot-check-passages"
DEFAULT_TABLES_DIR = EXP_DIR / "tables"
MIN_WORDS = 100
MAX_WORDS = 250
PASSAGES_PER_DOMAIN = 10
DEFAULT_SEED = 13

# ===============================
# Passage extraction helpers
# ===============================


def extract_clean_passage(text: str, min_words: int = MIN_WORDS, max_words: int = MAX_WORDS) -> str | None:
    """Extract one clean prose passage of min_words..max_words from document paragraphs.

    Args:
        text: Raw document text.
        min_words: Minimum word count.
        max_words: Maximum word count.

    Returns:
        Joined paragraph run inside the word range, or None if no clean run fits.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    clean = [
        p
        for p in paragraphs
        if len(p.split()) >= 12 and p[-1] in ".!?" and sum(ch.isalpha() for ch in p) / max(len(p), 1) >= 0.65
    ]
    if not clean:
        return None

    run: list[str] = []
    word_count = 0
    for para in clean:
        words = len(para.split())
        if word_count + words > max_words:
            if word_count >= min_words:
                return "\n\n".join(run)
            run = [para] if words <= max_words else []
            word_count = words if words <= max_words else 0
            continue
        run.append(para)
        word_count += words
        if word_count >= min_words:
            return "\n\n".join(run)
    return None


def draw_domain_passages(
    source_dir: Path,
    domain: str,
    source_name: str,
    count: int = PASSAGES_PER_DOMAIN,
    seed: int = DEFAULT_SEED,
    scan_limit: int = 400,
) -> list[dict[str, Any]]:
    """Draw deterministic clean prose passages from a curated .jsonl.gz source folder.

    Args:
        source_dir: Directory containing .jsonl.gz shards.
        domain: Domain label (`medical` or `scientific`).
        source_name: Curated source name (`povejmo_vemo_med` or `kas`).
        count: Number of passages to draw.
        seed: Random seed for shuffling candidate passages.
        scan_limit: Maximum candidate documents scanned before sampling.

    Returns:
        List of passage dictionaries with id, domain, source, source_doc_id, text, and word_count.
    """
    shards = sorted(source_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {source_dir}")

    candidates: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                passage = extract_clean_passage(str(rec.get("text", "")))
                if passage is None or passage in seen_texts:
                    continue
                seen_texts.add(passage)
                candidates.append(
                    {
                        "source_doc_id": str(rec.get("id", "")),
                        "domain": domain,
                        "source": source_name,
                        "text": passage,
                        "word_count": len(passage.split()),
                    }
                )
                if len(candidates) >= scan_limit:
                    break
        if len(candidates) >= scan_limit:
            break

    if len(candidates) < count:
        raise RuntimeError(f"Only found {len(candidates)} clean passages in {source_dir}; need {count}")

    rng = random.Random(seed)
    chosen = rng.sample(candidates, k=count)
    return [{"id": f"spot-{domain[:3]}-{idx + 1:02d}", **item} for idx, item in enumerate(chosen)]


# ===============================
# Dataset tables
# ===============================


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a UTF-8 CSV table with header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_suk_dataset_tables(suk_root: Path, tables_dir: Path) -> None:
    """Write dataset-suk-{summary,fields,statistics}.csv from locked ner/suk splits."""
    split_rows: list[dict[str, Any]] = []
    total_docs = 0
    total_spans = 0
    all_labels: Counter[str] = Counter()

    for split in ("train", "val", "test"):
        path = suk_root / f"{split}.jsonl.gz"
        docs = spans = words = 0
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                docs += 1
                words += len(str(rec.get("text", "")).split())
                for span in rec.get("spans") or []:
                    spans += 1
                    all_labels[str(span["label"])] += 1
        total_docs += docs
        total_spans += spans
        split_rows.append(
            {
                "split": split,
                "documents": docs,
                "spans": spans,
                "mean_words": round(words / max(docs, 1), 1),
            }
        )

    write_csv(
        tables_dir / "dataset-suk-summary.csv",
        ["statistic", "value", "note"],
        [
            {"statistic": "documents", "value": total_docs, "note": "locked train, val, and test splits"},
            {"statistic": "splits", "value": 3, "note": "train (1937), val (401), test (442)"},
            {"statistic": "gold_spans", "value": total_spans, "note": "five SUK entity types"},
            {"statistic": "labels", "value": len(all_labels), "note": ", ".join(sorted(all_labels))},
        ],
    )
    write_csv(
        tables_dir / "dataset-suk-fields.csv",
        ["field", "type", "distinct", "values"],
        [
            {"field": "id", "type": "string", "distinct": total_docs, "values": ""},
            {"field": "text", "type": "string", "distinct": total_docs, "values": ""},
            {
                "field": "spans",
                "type": "list[span]",
                "distinct": total_spans,
                "values": "PER, LOC, ORG, MISC, DERIV-PER",
            },
        ],
    )
    write_csv(
        tables_dir / "dataset-suk-statistics.csv",
        ["split", "documents", "spans", "mean_words"],
        sorted(split_rows, key=lambda r: -int(r["documents"])),
    )


def write_spot_check_tables(passages: list[dict[str, Any]], tables_dir: Path) -> None:
    """Write dataset-spot-check-passages-{summary,fields,statistics}.csv."""
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for item in passages:
        by_domain.setdefault(str(item["domain"]), []).append(item)

    stat_rows = [
        {
            "domain": domain,
            "source": items[0]["source"],
            "passages": len(items),
            "mean_words": round(sum(int(i["word_count"]) for i in items) / len(items), 1),
        }
        for domain, items in sorted(by_domain.items())
    ]
    write_csv(
        tables_dir / "dataset-spot-check-passages-summary.csv",
        ["statistic", "value", "note"],
        [
            {"statistic": "passages", "value": len(passages), "note": "10 medical and 10 scientific native passages"},
            {"statistic": "domains", "value": len(by_domain), "note": "medical (povejmo_vemo_med), scientific (kas)"},
        ],
    )
    write_csv(
        tables_dir / "dataset-spot-check-passages-fields.csv",
        ["field", "type", "distinct", "values"],
        [
            {"field": "id", "type": "string", "distinct": len(passages), "values": ""},
            {"field": "domain", "type": "string", "distinct": len(by_domain), "values": "medical, scientific"},
            {"field": "source", "type": "string", "distinct": len(by_domain), "values": "povejmo_vemo_med, kas"},
            {"field": "text", "type": "string", "distinct": len(passages), "values": ""},
            {
                "field": "word_count",
                "type": "integer",
                "distinct": len({i["word_count"] for i in passages}),
                "values": "",
            },
        ],
    )
    write_csv(
        tables_dir / "dataset-spot-check-passages-statistics.csv",
        ["domain", "source", "passages", "mean_words"],
        sorted(stat_rows, key=lambda r: -int(r["passages"])),
    )


# ===============================
# Main
# ===============================


def get_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Prepare 20 domain spot-check passages and dataset tables")
    parser.add_argument("--curated-root", type=Path, default=DEFAULT_CURATED_ROOT, help="Stage 06_sentence_dedup root")
    parser.add_argument("--suk-root", type=Path, default=DEFAULT_SUK_ROOT, help="Locked ner/suk split root")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output folder for spot-check JSONL"
    )
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR, help="Experiment tables/ folder")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 13)")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Draw the 20 passages and write all dataset statistics tables."""
    medical = draw_domain_passages(
        args.curated_root / "povejmo_vemo_med", "medical", "povejmo_vemo_med", seed=args.seed
    )
    scientific = draw_domain_passages(args.curated_root / "kas", "scientific", "kas", seed=args.seed)
    passages = medical + scientific

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "passages.jsonl"
    with open(out_file, "w", encoding="utf-8") as handle:
        for item in passages:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_suk_dataset_tables(args.suk_root, args.tables_dir)
    write_spot_check_tables(passages, args.tables_dir)
    print(f"Wrote {len(passages)} spot-check passages to {out_file} and dataset tables to {args.tables_dir}")


if __name__ == "__main__":
    main(get_args())
