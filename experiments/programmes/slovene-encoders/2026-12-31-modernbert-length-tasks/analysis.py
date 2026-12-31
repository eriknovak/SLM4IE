"""Count the frozen datasets for the ModernBERT duration comparison.

Args:
    --final: Directory containing the prepared data and manifest.
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/analysis.py
"""

import argparse
import json
import sys
from pathlib import Path

from prepare_tasks import HERE, PROJECT, SLUG, digest, read_rows

EXPERIMENTS = next(p for p in HERE.parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))
from table_rules import save_table  # noqa: E402

# ===============================
# Dataset statistics
# ===============================


def statistics(final: Path, tables: Path) -> None:
    """Summarise the exact model inputs, grouped by split and document."""
    tables.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((final / "manifest.json").read_text())
    scope = []
    for dataset in ("suk", "janes_tag", "ssj_ud"):
        grammar = dataset == "ssj_ud"
        item = "sentences" if grammar else "documents"
        name = dataset.replace("_", "-")
        counts = []
        items = []
        for path, metadata in manifest.items():
            if not path.startswith(dataset + "/"):
                continue
            if digest(final / path) != metadata["sha256"]:
                raise ValueError(f"Changed input {path}")
            rows = read_rows(final / path)
            items.extend(rows)
            split = Path(path).name.split(".")[0]
            documents = len({r["document"] for r in rows})
            units = sum(len(row["words" if grammar else "spans"]) for row in rows)
            counts.append(
                {"split": split, item: len(rows), "documents": documents, "words" if grammar else "entities": units}
            )
            scope.append(dict(dataset=dataset, split=split, items=len(rows), documents=documents, targets=units))

        # describe each item without putting source text in the report
        summary = [
            dict(statistic=item, value=len(items), note=""),
            dict(
                statistic="documents" if grammar else "splits",
                value=len({r["document"] for r in items}) if grammar else len(counts),
                note="",
            ),
        ]
        fields = []
        for key in items[0]:
            values = {json.dumps(r[key], sort_keys=True) for r in items}
            fields.append(dict(field=key, type="text", distinct=len(values), values=""))
        for suffix, records in [("summary", summary), ("fields", fields), ("statistics", counts)]:
            save_table(records, tables / f"dataset-{name}-{suffix}.csv")
    save_table(scope, tables / "scoping-splits.csv")


# ===============================
# Main
# ===============================


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final",
        type=Path,
        default=PROJECT / "data/experiments" / SLUG / "final",
        help="Directory holding the frozen splits",
    )
    return parser.parse_args()


if __name__ == "__main__":
    statistics(get_args().final, HERE / "tables")
