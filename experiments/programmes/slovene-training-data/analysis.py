r"""Draw the At a glance figure and table of the Slovene training data programme.

The programme asks whether open Slovene sources give a dataset large and clean
enough to train tokenizers and small models and to fine-tune them for
information extraction. This script shows what the corpus holds and where
examples are missing, read from the members' committed tables, never from
MLflow:

- `kpi-coverage-slovenian`: the curated corpus per domain on the loosened
  build, each document labelled with its own domain, split into openly
  licensed and restricted text; and the catalogue of Slovene datasets that
  carry extraction annotation.

The table's native documents are empty for a domain whose native datasets
all lack a size in the catalogue.

It writes:

- `figures/corpus-tokens-by-domain.svg`: estimated tokens per domain in the
  curated corpus, open and restricted text stacked;
- `tables/extraction-examples-by-domain.csv`: per domain, the annotated
  extraction documents written in Slovene and those translated or generated,
  the largest native dataset, and whether the native ones reach the examples
  target of 10,000 where the project sets one.

Run it from the repo root:

    uv run --group analysis python experiments/programmes/slovene-training-data/analysis.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from datachart.charts import BarChart
from datachart.constants import BAR_MODE, LEGEND_LOCATION, ORIENTATION, SORT

# find the shared report helpers in experiments/tools/, or in experiments/ itself
EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))
from create_assets import ONE_COLUMN, save_figure, save_table  # noqa: E402  — path set above

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"
COVERAGE = HERE / "2026-10-21-kpi-coverage-slovenian" / "tables"
TOKENS_FIGURE = "corpus-tokens-by-domain"
EXAMPLES_TABLE = "extraction-examples-by-domain"

# the build the programme now trains on, and the labelling rule its targets clear under
BUILD = "loosened"
LABELS = "document"
TOKENS_PER_BILLION = 1e9

# the domains the project sets an examples target for, and the target
TARGET_DOMAINS = ("science", "medical")
EXAMPLES_TARGET = 10_000
NATIVE = "native"
# the series of the figure: the column it reads and its legend name
OPEN = "openly licensed"
RESTRICTED = "restricted licence"

# ===============================
# Helpers
# ===============================


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read one committed table as a list of rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tokens_figure(rows: list[dict[str, str]]) -> BarChart:
    """Draw each domain's estimated tokens in the curated corpus, open and restricted text stacked.

    Args:
        rows: The corpus rows of one build and labelling rule, one per domain.

    Returns:
        The datachart figure.
    """
    # one series per licence, one bar per domain
    open_tokens = {r["domain"]: int(r["open_tokens_estimated"]) for r in rows}
    all_tokens = {r["domain"]: int(r["tokens_estimated"]) for r in rows}
    series = [
        [{"label": d, "y": open_tokens[d] / TOKENS_PER_BILLION} for d in all_tokens],
        [{"label": d, "y": (all_tokens[d] - open_tokens[d]) / TOKENS_PER_BILLION} for d in all_tokens],
    ]
    return BarChart(
        series,
        title="Curated tokens by domain",
        xlabel="estimated tokens (billions)",
        ylabel="domain of the document",
        subtitle=[OPEN, RESTRICTED],
        bar_mode=BAR_MODE.STACK,
        orientation=ORIENTATION.HORIZONTAL,
        sort=SORT.ASCENDING,
        sort_by=OPEN,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.LOWER_RIGHT},
        xmin=0,
        figsize=ONE_COLUMN,
    )


def examples_rows(catalogue: list[dict[str, str]]) -> list[dict[str, object]]:
    """Sum the catalogue's extraction datasets per domain, native and not.

    A dataset whose size the catalogue does not know adds to the dataset
    count only.

    Args:
        catalogue: The rows of the extraction-examples catalogue.

    Returns:
        One row per domain, the domains with a target first.
    """
    # gather each domain's datasets
    by_domain: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in catalogue:
        by_domain[row["domain"]].append(row)

    # sum native and other documents, and name the largest native dataset
    rows = []
    for domain, datasets in by_domain.items():
        native = [d for d in datasets if d["provenance"] == NATIVE]
        other = [d for d in datasets if d["provenance"] != NATIVE]
        # a domain whose native datasets all lack a size has an unknown count, not zero
        sized = [int(d["documents"]) for d in native if d["documents"]]
        native_documents = sum(sized) if sized else None
        largest = max((d for d in native if d["documents"]), key=lambda d: int(d["documents"]), default=None)
        has_target = domain in TARGET_DOMAINS
        rows.append(
            {
                "domain": domain,
                "has_target": "yes" if has_target else "no",
                "native_datasets": len(native),
                "native_documents": native_documents,
                "translated_or_generated_documents": sum(int(d["documents"]) for d in other if d["documents"]),
                "largest_native_dataset": largest["dataset"] if largest else None,
                "native_reaches_target": ("yes" if sum(sized) >= EXAMPLES_TARGET else "no") if has_target else None,
            }
        )
    return sorted(rows, key=lambda r: (r["has_target"] != "yes", -int(r["native_documents"] or 0)))


# ===============================
# Main
# ===============================


def main() -> None:
    """Write the programme's At a glance figure and table."""
    # the figure: the curated corpus per domain
    corpus = [
        r
        for r in read_csv(COVERAGE / "corpus-documents-by-domain.csv")
        if r["build"] == BUILD and r["labels"] == LABELS
    ]
    FIGURES_DIR.mkdir(exist_ok=True)
    save_figure(lambda: tokens_figure(corpus), FIGURES_DIR / f"{TOKENS_FIGURE}.svg")

    # the table: extraction examples per domain
    TABLES_DIR.mkdir(exist_ok=True)
    save_table(
        examples_rows(read_csv(COVERAGE / "catalogue-ie-examples-by-domain.csv")), TABLES_DIR / f"{EXAMPLES_TABLE}.csv"
    )


if __name__ == "__main__":
    main()
