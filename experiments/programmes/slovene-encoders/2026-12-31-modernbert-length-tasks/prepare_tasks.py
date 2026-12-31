"""Freeze the supervised splits for the ModernBERT duration comparison.

Args:
    --data: Project data directory (default: data).
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/prepare_tasks.py
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import yaml

# ===============================
# Constants
# ===============================

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
SLUG = "modernbert-length-tasks"
SPLITS = {"train": "train", "val": "dev", "test": "test"}
EXPECTED = {"suk": [1934, 401, 440], "janes_tag": [424], "ssj_ud": [10903, 1250, 1282]}


# ===============================
# Helpers
# ===============================


def digest(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_treebank(path: Path) -> list[dict]:
    """Read syntactic words with their document, sentence, tags and basic tree."""
    sentences = []
    document = None
    for block in path.read_text(encoding="utf8").strip().split("\n\n"):
        sentence_id = None
        rows = []
        for line in block.splitlines():
            if line.startswith("# newdoc id = "):
                document = line.split(" = ", 1)[1]
            elif line.startswith("# sent_id = "):
                sentence_id = line.split(" = ", 1)[1]
            elif line.partition("\t")[0].isdigit():
                rows.append(line.split("\t"))

        # preserve the published word indices used by the head column
        if not document or not sentence_id or not rows:
            raise ValueError(f"{path}: missing document, sentence id or words at sentence {len(sentences)}")
        heads = [int(row[6]) for row in rows]
        if [int(row[0]) for row in rows] != list(range(1, len(rows) + 1)) or heads.count(0) != 1:
            raise ValueError(f"{path}: invalid tree at {sentence_id}")
        for word in range(1, len(rows) + 1):
            seen = set()
            while word:
                if word in seen or not 1 <= word <= len(rows):
                    raise ValueError(f"{path}: cycle or invalid arc at {sentence_id}")
                seen.add(word)
                word = heads[word - 1]
        sentences.append(
            dict(
                id=sentence_id,
                document=document,
                words=[r[1] for r in rows],
                tags=[r[3] for r in rows],
                heads=heads,
                relations=[r[7].split(":")[0] for r in rows],
            )
        )
    return sentences


def read_rows(path: Path) -> list[dict]:
    """Load a gzip-compressed task split."""
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def datasets(data: Path):
    """Yield the registry-defined splits without changing their source files."""
    registry = yaml.safe_load((PROJECT / "configs/data/tasks.yaml").read_text())["entries"]
    for dataset in EXPECTED:
        for split, expected in zip(["test"] if dataset == "janes_tag" else SPLITS, EXPECTED[dataset], strict=True):
            if dataset == "ssj_ud":
                source = data / "raw/ssj_ud" / f"sl_ssj-ud-{SPLITS[split]}.conllu"
                rows = read_treebank(source)
            else:
                entry = registry[f"ner/{dataset}"]
                source = data / "tasks/ner" / dataset / entry["splits"][split]
                drop = set(entry["source"].get("exclude_doc_ids", []))
                rows = [
                    dict(row, document=row["id"]) for row in read_rows(source) if row["id"].split(":")[-1] not in drop
                ]
            if len(rows) != expected or len({r["id"] for r in rows}) != expected:
                raise ValueError(f"{source}: expected {expected} unique items, got {len(rows)} rows")
            yield dataset, split, source, rows


def prepare(data: Path) -> None:
    """Write deterministic copies and provenance. Refuse changes to frozen files."""
    final = data / "experiments" / SLUG / "final"
    manifest = {}
    for dataset, split, source, rows in datasets(data):
        target = final / dataset / f"{split}.jsonl.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        if target.exists():
            if read_rows(target) != rows:
                raise ValueError(f"Different frozen split at {target}")
        else:
            with target.open("xb") as stream:
                stream.write(gzip.compress(payload, mtime=0))
        manifest[str(target.relative_to(final))] = dict(
            source=str(source.relative_to(data)), source_sha256=digest(source), sha256=digest(target), items=len(rows)
        )
    path = final / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Different source manifest at {path}")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2) + "\n")


# ===============================
# Main
# ===============================


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data", help="Project data directory (default: data)")
    return parser.parse_args()


if __name__ == "__main__":
    prepare(get_args().data)
