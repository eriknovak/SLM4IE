"""Count documents shared between a pretraining split and an evaluation set, for the leak checks.

One subcommand per check:

- `validation`: documents of the new corpus's validation split that sit in the pilot's training
  split, matched by document id (D4); expected 0, since the split hashes the document id with the
  same seed and share.
- `test`: NER test documents whose text the pilot's or the new corpus's training split holds word
  for word (C1, C3): a test document counts when any 32-token window of its text, tokenized as
  the corpus was, appears in a training sample. A byte-level BPE tokenizer encodes each
  space-led word the same way wherever it stands, so a shared run of words is a shared run of ids.

The pretokenized corpora are read through their parquet copies, whose `id` column holds each
sample's `<source>:<document>#<chunk>` and whose `input_ids` hold its tokens. Each subcommand
writes one table to this record's tables/.

Args:
    validation --pilot DIR  the pilot's pretokenized corpus (default: pretokenized/sentence-dedup/bpe-32000-modernbert-1024)
    validation --new DIR    the new pretokenized corpus (default: pretokenized/sentence-dedup-looser/bpe-32000-modernbert-1024)
    test --pilot DIR        as above
    test --new DIR          as above
    test --max-workers N    files scanned in parallel; 0 sizes the pool by memory (default: 0)

Example:
    uv run --group pretokenize python \
        experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/count_split_overlap.py test
"""

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tqdm import tqdm

from slm4ie.utils.parallel import choose_workers, run_parallel

# the table rules import only the standard library, so they load in the pretokenize environment
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "experiments") / "tools"))
from table_rules import save_table  # noqa: E402

# ===============================
# Constants
# ===============================

RECORD_DIR = Path(__file__).resolve().parent
REPO_ROOT = RECORD_DIR.parents[3]
DATA = REPO_ROOT / "data"
PRETOKENIZED = DATA / "pretokenized"
PILOT_CORPUS = PRETOKENIZED / "sentence-dedup" / "bpe-32000-modernbert-1024"
NEW_CORPUS = PRETOKENIZED / "sentence-dedup-looser" / "bpe-32000-modernbert-1024"
TOKENIZER = DATA / "tokenizers" / "bpe-32000" / "hf-modernbert" / "tokenizer.json"
TEST_ENTRIES = ("ner/ssj500k", "ner/suk")  # the pooled test splits every clause reads
WINDOW = 32  # tokens a shared run must span, about 12 words
HASH_BASE = np.uint64(0x9E3779B97F4A7C15)  # odd multiplier of the rolling hash, mod 2**64
CHUNK_TOKENS = 20_000_000  # tokens hashed at once in a file
MEMORY_PER_WORKER_GB = 3.0  # one file's tokens plus one piece's hashes and temporaries

# ===============================
# Helper functions
# ===============================


def document_ids(corpus: Path, split: str) -> set[str]:
    """Read the document ids of one split of a pretokenized corpus.

    Args:
        corpus: The pretokenized corpus folder, holding `parquet/<split>/*.parquet`.
        split: `train` or `validation`.

    Returns:
        Each document id once, the sample id without its `#<chunk>` suffix.

    Raises:
        FileNotFoundError: If the split holds no parquet file.
    """
    documents = set()
    for path in tqdm(parquet_files(corpus, split), desc=f"{corpus.parent.name} {split}", unit="file"):
        for sample_id in pq.read_table(path, columns=["id"]).column("id").to_pylist():
            documents.add(sample_id.rsplit("#", 1)[0])
    return documents


def parquet_files(corpus: Path, split: str) -> list[Path]:
    """List the parquet files of one split of a pretokenized corpus.

    Args:
        corpus: The pretokenized corpus folder.
        split: `train` or `validation`.

    Returns:
        The files, sorted.

    Raises:
        FileNotFoundError: If the split holds no parquet file.
    """
    files = sorted((corpus / "parquet" / split).glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {corpus / 'parquet' / split}")
    return files


def count_validation_overlap(pilot: Path, new: Path) -> list[dict[str, str | int]]:
    """Count, per source, the new validation documents that the pilot trained on.

    Args:
        pilot: The pilot's pretokenized corpus.
        new: The new pretokenized corpus.

    Returns:
        One row per source of the new validation split: its documents and how many of them sit in
        the pilot's training split, sorted by source.
    """
    validation = document_ids(new, "validation")
    pilot_train = document_ids(pilot, "train")
    shared = validation & pilot_train
    totals = Counter(document.split(":", 1)[0] for document in validation)
    counts = Counter(document.split(":", 1)[0] for document in shared)
    return [
        {"source": source, "validation_documents": totals[source], "in_pilot_train": counts[source]}
        for source in sorted(totals)
    ]


def window_hashes(ids: np.ndarray) -> np.ndarray:
    """Hash every window of `WINDOW` consecutive token ids with a polynomial rolling hash.

    Args:
        ids: One token sequence.

    Returns:
        One 64-bit hash per window start, empty when the sequence is shorter than a window.
    """
    count = len(ids) - WINDOW + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint64)
    values = ids.astype(np.uint64)
    hashes = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for offset in range(WINDOW):
            hashes = hashes * HASH_BASE + values[offset : offset + count]
    return hashes


def test_windows(tokenizer: Tokenizer) -> tuple[dict[int, set[str]], dict[str, str]]:
    """Hash every window of every test document of the NER entries.

    Args:
        tokenizer: The bpe-32000 tokenizer the corpora were tokenized with.

    Returns:
        Each window hash with the test documents it comes from, and each document's entry.
    """
    owners: dict[int, set[str]] = {}
    entry_of = {}
    for entry in TEST_ENTRIES:
        with gzip.open(DATA / "tasks" / entry / "test.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                document = json.loads(line)
                entry_of[document["id"]] = entry
                ids = np.array(tokenizer.encode(document["text"], add_special_tokens=False).ids)
                for value in window_hashes(ids).tolist():
                    owners.setdefault(value, set()).add(document["id"])
    return owners, entry_of


def scan_file(path: str, wanted: np.ndarray) -> list[int]:
    """Find which of the wanted window hashes occur in one parquet file's samples.

    Args:
        path: The parquet file.
        wanted: The test window hashes, sorted.

    Returns:
        The wanted hashes found in the file.
    """
    # hash the file's samples end to end; a window across two samples matches no test window
    column = pq.read_table(path, columns=["input_ids"]).column("input_ids").combine_chunks()
    tokens = column.flatten().to_numpy()

    # hash in pieces that overlap by one window, so no window is lost at a piece's edge
    found = set()
    for start in range(0, max(len(tokens) - WINDOW + 1, 1), CHUNK_TOKENS):
        hashes = window_hashes(tokens[start : start + CHUNK_TOKENS + WINDOW - 1])
        found.update(hashes[np.isin(hashes, wanted)].tolist())
    return sorted(found)


def count_test_overlap(
    corpora: dict[str, Path], max_workers: int, *, save_ids: bool = False
) -> list[dict[str, str | int]]:
    """Count, per corpus and test entry, the test documents a training split holds word for word.

    Args:
        corpora: The pretokenized corpora by name.
        max_workers: Files scanned in parallel; 0 sizes the pool by memory.
        save_ids: Keep dataset-qualified document ids locally for the sensitivity analysis.

    Returns:
        One row per corpus and entry: the test documents and how many share a window with the
        corpus's training split.

    Raises:
        RuntimeError: If a file failed to scan.
    """
    owners, entry_of = test_windows(Tokenizer.from_file(str(TOKENIZER)))
    wanted = np.array(sorted(owners), dtype=np.uint64)
    rows = []
    for name, corpus in corpora.items():
        files = [str(path) for path in parquet_files(corpus, "train")]
        workers = choose_workers(max_workers, len(files), MEMORY_PER_WORKER_GB, label=f"test overlap {name}")
        results, failures = run_parallel(
            scan_file, files, max_workers=workers, desc=name, kwargs_for=lambda _key: {"wanted": wanted}
        )
        if failures:
            raise RuntimeError(f"{len(failures)} files failed to scan in {name}, first {failures[0][0]}")
        shared = {document for hits in results.values() for value in hits for document in owners[value]}
        if save_ids:
            target = DATA / "experiments" / "modernbert-corpus-length-slovenian" / "interim"
            ids = sorted(f"{entry_of[doc].split('/')[-1]}/{doc}" for doc in shared)
            (target / f"overlap-{name}.json").write_text(json.dumps(ids), encoding="utf-8")
        for entry in TEST_ENTRIES:
            documents = [document for document, owner in entry_of.items() if owner == entry]
            rows.append(
                {
                    "corpus": name,
                    "entry": entry,
                    "test_documents": len(documents),
                    "with_shared_text": sum(document in shared for document in documents),
                }
            )
    return rows


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("validation", "new validation documents in the pilot's training split"),
        ("test", "NER test documents whose text a training split holds"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--pilot", type=Path, default=PILOT_CORPUS, help="the pilot's pretokenized corpus")
        command.add_argument("--new", type=Path, default=NEW_CORPUS, help="the new pretokenized corpus")
    commands.choices["test"].add_argument("--max-workers", type=int, default=0, help="files scanned in parallel")
    commands.choices["test"].add_argument("--save-ids", action="store_true")
    commands.choices["validation"].add_argument("--reverse", action="store_true")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the chosen check and write its table.

    Args:
        args: The parsed arguments.
    """
    if args.command == "validation":
        if args.reverse:
            reverse = count_validation_overlap(args.new, args.pilot)
            for row in reverse:
                row["in_rebuilt_train"] = row.pop("in_pilot_train")
            save_table(reverse, RECORD_DIR / "tables" / "pilot-validation-documents-in-rebuilt-train-by-source.csv")
            return
        rows = count_validation_overlap(args.pilot, args.new)
        save_table(rows, RECORD_DIR / "tables" / "validation-documents-in-pilot-train-by-source.csv")
        shared = sum(int(row["in_pilot_train"]) for row in rows)
        documents = sum(int(row["validation_documents"]) for row in rows)
        print(f"{shared} of {documents} new validation documents sit in the pilot's training split")

    elif args.command == "test":
        rows = count_test_overlap({"pilot": args.pilot, "new": args.new}, args.max_workers, save_ids=args.save_ids)
        save_table(rows, RECORD_DIR / "tables" / "test-documents-in-train-by-corpus.csv")
        for row in rows:
            print(f"{row['corpus']} {row['entry']}: {row['with_shared_text']} of {row['test_documents']} documents")


if __name__ == "__main__":
    main(get_args())
