r"""Table the datasets of gliner-backbones-slovenian and, later, score its runs.

`data` writes the summary, fields and statistics tables behind each row of the
record's `## Datasets`:

- Pile-NER, the English GLiNER training set (D2): records, spans, labels and
  lengths, and its most frequent labels;
- the SUK training split as GLiNER window records, for the second comparison
  (M4): windows, converted and refused spans, and spans per label;
- the Slovene NER validation and test splits of the four entries the runs are
  scored on (D4, M5): documents, sentence windows and spans per entry, split
  and label.

Every table goes through `save_table` from the shared `create_assets.py`, which
checks the rules of labflow's `tables.md` before writing.

Run it with:

    uv run --group analysis --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/gliner-backbones-slovenian/analysis.py data
"""

import argparse
import logging
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from slm4ie.evaluation.gliner_models import (
    GlinerRecord,
    read_gliner_records,
    split_gliner_words,
    task_examples_to_gliner,
)
from slm4ie.evaluation.prompts import sentence_windows
from slm4ie.utils.config import load_yaml

# find the shared report helpers in experiments/tools/
EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from create_assets import save_table  # noqa: E402  — path set above
from train_gliner import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_DATA_DIR,
    SPLITS,
    SUK_TRAIN_ENTRY,
    entry_label_strings,
    load_split,
    pile_ner_path,
)

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
# Pile-NER names over 19,000 labels; the statistics table keeps the most frequent
TOP_LABELS = 25
# a fields table lists at most this many values of a categorical field, most frequent first
MAX_LISTED_VALUES = 5

# ===============================
# Helpers
# ===============================


def write_table(name: str, rows: list[dict[str, Any]]) -> None:
    """Write rows to `tables/<name>.csv` through `save_table`, the header holding every row's keys.

    Args:
        name: The table's name stem.
        rows: Rows; a key a row lacks is written empty.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    save_table(rows, TABLES_DIR / f"{name}.csv", columns=columns)


def record_fields(records: list[GlinerRecord], with_labels: bool) -> list[dict[str, Any]]:
    """Build the fields table of a GLiNER record set.

    Args:
        records: The records.
        with_labels: Whether the records carry the label strings they train against.

    Returns:
        `field`, `type`, `distinct`, `values` rows.
    """
    labels = Counter(label for record in records for _, _, label in record["ner"])
    rows = [
        {"field": "tokenized_text", "type": "text", "distinct": None, "values": None},
        {"field": "ner.start", "type": "numeric", "distinct": None, "values": None},
        {"field": "ner.end", "type": "numeric", "distinct": None, "values": None},
        {
            "field": "ner.label",
            "type": "categorical",
            "distinct": len(labels),
            "values": "; ".join(label for label, _ in labels.most_common(MAX_LISTED_VALUES)),
        },
    ]
    if with_labels:
        trained = sorted({label for record in records for label in record.get("ner_labels", [])})
        rows.append(
            {"field": "ner_labels", "type": "categorical", "distinct": len(trained), "values": "; ".join(trained)}
        )
    return rows


def label_rows(records: list[GlinerRecord], limit: int | None = None) -> list[dict[str, Any]]:
    """Count spans and records per label, most frequent first.

    Args:
        records: The records.
        limit: Keep only this many labels.

    Returns:
        One row per label.
    """
    spans = [(end - start + 1, label) for record in records for start, end, label in record["ner"]]
    counts = Counter(label for _, label in spans)
    rows = []
    for label, count in counts.most_common(limit):
        widths = [width for width, name in spans if name == label]
        rows.append(
            {
                "label": label,
                "spans": count,
                "share_pct": 100 * count / len(spans),
                "mean_span_words": statistics.mean(widths),
                "records_with_label": sum(1 for r in records if any(name == label for _, _, name in r["ner"])),
            }
        )
    return rows


# ===============================
# Datasets
# ===============================


def pile_ner_tables(config: dict[str, Any], data_dir: Path) -> None:
    """Write the Pile-NER tables.

    Args:
        config: The experiment config.
        data_dir: The experiment's data folder.
    """
    training_set = read_gliner_records(pile_ner_path(data_dir) / "data.json")
    records = training_set.records
    lengths = [len(record["tokenized_text"]) for record in records]
    max_len = config["architectures"]["span"]["max_len"]
    labels = {label for record in records for _, _, label in record["ner"]}
    write_table(
        "dataset-pile-ner-summary",
        [
            {"statistic": "records", "value": len(records), "note": "English passages, one training record each"},
            {"statistic": "labels", "value": len(labels), "note": "distinct free-form label names"},
            {"statistic": "spans", "value": sum(len(r["ner"]) for r in records), "note": "after dropping bad spans"},
            {"statistic": "dropped_spans", "value": training_set.dropped_spans, "note": "an index past the words"},
            {"statistic": "median_record_words", "value": statistics.median_low(lengths), "note": ""},
            {"statistic": "max_record_words", "value": max(lengths), "note": f"the model reads at most {max_len}"},
            {
                "statistic": "records_over_max_words",
                "value": sum(length > max_len for length in lengths),
                "note": f"cut at {max_len} words in training",
            },
        ],
    )
    write_table("dataset-pile-ner-fields", record_fields(records, with_labels=False))
    write_table("dataset-pile-ner-statistics", label_rows(records, TOP_LABELS))


def suk_train_tables(config: dict[str, Any]) -> None:
    """Write the tables of the SUK training split as GLiNER window records.

    Args:
        config: The experiment config.
    """
    examples = load_split(SUK_TRAIN_ENTRY, "train")
    conversion = task_examples_to_gliner(examples, entry_label_strings(config, SUK_TRAIN_ENTRY), config["window_chars"])
    records = conversion.records
    lengths = [len(record["tokenized_text"]) for record in records]
    write_table(
        "dataset-suk-train-summary",
        [
            {"statistic": "windows", "value": len(records), "note": "one training record per sentence window"},
            {"statistic": "documents", "value": len(examples), "note": "SUK training documents, no ssj500k ones"},
            {"statistic": "converted_spans", "value": conversion.converted_spans, "note": "on word edges"},
            {
                "statistic": "refused_spans",
                "value": conversion.refused_spans,
                "note": "split a word or cross a window edge",
            },
            {
                "statistic": "windows_without_spans",
                "value": sum(1 for record in records if not record["ner"]),
                "note": "teach the model to predict none",
            },
            {"statistic": "median_window_words", "value": statistics.median_low(lengths), "note": ""},
            {"statistic": "max_window_words", "value": max(lengths), "note": ""},
        ],
    )
    write_table("dataset-suk-train-fields", record_fields(records, with_labels=True))
    write_table("dataset-suk-train-statistics", label_rows(records))


def evaluation_tables(config: dict[str, Any]) -> None:
    """Write the tables of the Slovene NER validation and test splits.

    Args:
        config: The experiment config.
    """
    summary: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    labels: Counter[str] = Counter()
    all_documents = 0
    for entry in config["evaluation"]["entries"]:
        for split in SPLITS:
            examples = load_split(entry, split)
            spans = [span for example in examples for span in example["spans"]]
            windows = [w for example in examples for w in sentence_windows(example["text"], config["window_chars"])]
            all_documents += len(examples)
            name = f"{entry.split('/')[1]}_{split}"
            summary += [
                {"statistic": f"{name}_documents", "value": len(examples), "note": ""},
                {"statistic": f"{name}_windows", "value": len(windows), "note": "sentence windows read"},
            ]
            counts = Counter(span["label"] for span in spans)
            labels.update(counts)
            for label, count in counts.most_common():
                rows.append(
                    {
                        "entry": entry,
                        "split": split,
                        "label": label,
                        "spans": count,
                        "share_pct": 100 * count / len(spans),
                        "documents": len(examples),
                        "windows": len(windows),
                        "max_window_words": max(len(split_gliner_words(w.text)) for w in windows),
                    }
                )

    write_table(
        "dataset-slovene-ner-summary",
        [
            {"statistic": "documents", "value": all_documents, "note": "validation and test of every entry"},
            {
                "statistic": "entries",
                "value": len(config["evaluation"]["entries"]),
                "note": "pooled: " + ", ".join(config["evaluation"]["pooled"]),
            },
            *summary,
        ],
    )
    write_table(
        "dataset-slovene-ner-fields",
        [
            {"field": "id", "type": "text", "distinct": None, "values": None},
            {"field": "text", "type": "text", "distinct": None, "values": None},
            {"field": "spans.start", "type": "numeric", "distinct": None, "values": None},
            {"field": "spans.end", "type": "numeric", "distinct": None, "values": None},
            {
                "field": "spans.label",
                "type": "categorical",
                "distinct": len(labels),
                "values": "; ".join(label for label, _ in labels.most_common(MAX_LISTED_VALUES)),
            },
        ],
    )
    write_table("dataset-slovene-ner-statistics", rows)


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="the experiment config")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="the experiment's data folder")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="table the datasets the runs read")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Dispatch the subcommand.

    Args:
        args: Parsed command-line arguments.
    """
    config = load_yaml(args.config)
    if args.command == "data":
        pile_ner_tables(config, args.data_dir)
        suk_train_tables(config)
        evaluation_tables(config)


if __name__ == "__main__":
    main(get_args())
