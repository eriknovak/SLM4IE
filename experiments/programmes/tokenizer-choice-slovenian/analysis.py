r"""Draw the At a glance figure and table of the Slovene tokenizer choice programme.

The programme asks which tokenizer a small Slovene model should use. This
script sets the six algorithms of the vocabulary sweep side by side on the two
properties the choice weighs, compression and how closely the cuts follow
morpheme boundaries, read from the members' committed tables, never from
MLflow:

- `morph-gold-slovenian`: each tokenizer's corpus and morph metrics across the
  sweep, whether each metric still improves at the largest vocabulary, and
  each tokenizer's training cost.

It writes:

- `figures/tokenizer-boundary-f1-by-fertility.svg`: each algorithm's
  morpheme-boundary F1 on the manually checked forms against its fertility
  (tokens per word), one line through the four vocabulary sizes;
- `tables/tokenizer-metrics-by-algorithm.csv`: each algorithm at the largest
  vocabulary, 128k: what it is, its compression, its morph metrics with the
  interval of boundary F1, its training time, and whether fertility and
  boundary F1 still improve from 64k to 128k.

Run it from the repo root:

    uv run --group analysis python experiments/programmes/tokenizer-choice-slovenian/analysis.py
"""

import csv
import sys
from pathlib import Path

from datachart.charts import LineChart
from datachart.constants import LEGEND_LOCATION, LINE_MARKER, SHOW_GRID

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
SWEEP = HERE / "2026-10-25-morph-gold-slovenian" / "tables"
TRADE_OFF_FIGURE = "tokenizer-boundary-f1-by-fertility"
METRICS_TABLE = "tokenizer-metrics-by-algorithm"

# the metrics the table reads, each on the slice it is reported on
CORPUS_SLICE = "evaluation sample"
MORPH_SLICE = "manual forms"
CORPUS_METRICS = ("fertility", "chars_per_token", "renyi_efficiency")
MORPH_METRICS = ("morph_score_f1", "morph_edit_distance", "morph_consistency")
LARGEST_VOCAB = 128_000
VOCAB_PER_K = 1000
STILL_IMPROVING = "still improving"

# each algorithm: its name, what it is, and its marker
ALGORITHMS = {
    "unigram": ("Unigram", "SentencePiece unigram language model"),
    "morphbpe": ("MorphBPE", "BPE trained without merges across morpheme boundaries"),
    "wordpiece": ("WordPiece", "BERT WordPiece"),
    "charbpe": ("character BPE", "BPE over characters"),
    "bpe": ("BPE", "byte-level BPE"),
    "morphpiece": ("MorphPiece", "byte-level BPE with a table of morpheme cuts"),
}
MARKERS = {
    "bpe": LINE_MARKER.CIRCLE,
    "charbpe": LINE_MARKER.SQUARE,
    "wordpiece": LINE_MARKER.TRIANGLE,
    "unigram": LINE_MARKER.DIAMOND,
    "morphbpe": LINE_MARKER.TRIANGLE_DOWN,
    "morphpiece": LINE_MARKER.PENTAGON,
}

# ===============================
# Helpers
# ===============================


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read one committed table as a list of rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_values(rows: list[dict[str, str]]) -> dict[tuple[str, int, str], dict[str, str]]:
    """Index the sweep's metric rows by algorithm, vocabulary size and metric, each on its own slice."""
    wanted = {**dict.fromkeys(CORPUS_METRICS, CORPUS_SLICE), **dict.fromkeys(MORPH_METRICS, MORPH_SLICE)}
    return {
        (r["algorithm"], int(r["vocab_size"]), r["metric"]): r for r in rows if wanted.get(r["metric"]) == r["slice"]
    }


def trade_off_figure(values: dict[tuple[str, int, str], dict[str, str]], sizes: list[int]) -> LineChart:
    """Draw each algorithm's boundary F1 against its fertility, one line through the vocabulary sizes.

    A larger vocabulary cuts words into fewer tokens, so each line runs from
    its 16k point on the right to its 128k point on the left. Up and to the
    left is better on both.

    Args:
        values: The metric rows by algorithm, vocabulary size and metric.
        sizes: The vocabulary sizes, smallest first.

    Returns:
        The datachart figure.
    """
    lines = [
        [
            {
                "x": float(values[(a, v, "fertility")]["value"]),
                "y": float(values[(a, v, "morph_score_f1")]["value"]),
            }
            for v in sizes
        ]
        for a in ALGORITHMS
    ]
    return LineChart(
        lines,
        subtitle=[name for name, _ in ALGORITHMS.values()],
        style=[{"plot_line_marker": MARKERS[a]} for a in ALGORITHMS],
        title="Morpheme cuts by compression",
        xlabel=(
            "Fertility (tokens per word, lower is better);\n"
            f"each line runs from a {sizes[0] // VOCAB_PER_K}k vocabulary (right) to {sizes[-1] // VOCAB_PER_K}k (left)"
        ),
        ylabel="Morpheme-boundary F1,\nmanually checked forms",
        show_grid=SHOW_GRID.BOTH,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_RIGHT},
        figsize=ONE_COLUMN,
    )


def table_rows(
    values: dict[tuple[str, int, str], dict[str, str]],
    levelling: list[dict[str, str]],
    cost: list[dict[str, str]],
) -> list[dict[str, object]]:
    """One row per algorithm at the largest vocabulary, best boundary F1 first.

    Args:
        values: The metric rows by algorithm, vocabulary size and metric.
        levelling: The sweep's reading of whether each metric still improves at 128k.
        cost: Each tokenizer's training time.

    Returns:
        The table's rows.
    """
    reading = {(r["algorithm"], r["metric"], r["slice"]): r["reading"] for r in levelling}
    hours = {(r["algorithm"], int(r["vocab_size"])): float(r["train_hours"]) for r in cost}
    rows = []
    for algorithm, (name, kind) in ALGORITHMS.items():
        f1 = values[(algorithm, LARGEST_VOCAB, "morph_score_f1")]
        rows.append(
            (
                float(f1["value"]),
                {
                    "algorithm": name,
                    "method": kind,
                    "vocab_size": LARGEST_VOCAB,
                    **{m: float(values[(algorithm, LARGEST_VOCAB, m)]["value"]) for m in CORPUS_METRICS},
                    "boundary_f1": float(f1["value"]),
                    "boundary_f1_low": float(f1["ci_low"]),
                    "boundary_f1_high": float(f1["ci_high"]),
                    "morph_edit_distance": float(values[(algorithm, LARGEST_VOCAB, "morph_edit_distance")]["value"]),
                    "morph_consistency": float(values[(algorithm, LARGEST_VOCAB, "morph_consistency")]["value"]),
                    "train_hours": hours[(algorithm, LARGEST_VOCAB)],
                    "fertility_still_improving": "yes"
                    if reading[(algorithm, "fertility", CORPUS_SLICE)] == STILL_IMPROVING
                    else "no",
                    "boundary_f1_still_improving": "yes"
                    if reading[(algorithm, "morph_score_f1", MORPH_SLICE)] == STILL_IMPROVING
                    else "no",
                },
            )
        )
    return [row for _, row in sorted(rows, key=lambda pair: -pair[0])]


# ===============================
# Main
# ===============================


def main() -> None:
    """Write the programme's At a glance figure and table."""
    # read the sweep
    values = metric_values(read_csv(SWEEP / "sweep-metrics-by-vocab.csv"))
    sizes = sorted({v for _, v, _ in values})

    # the figure: compression against morpheme cuts across the sweep
    FIGURES_DIR.mkdir(exist_ok=True)
    save_figure(lambda: trade_off_figure(values, sizes), FIGURES_DIR / f"{TRADE_OFF_FIGURE}.svg")

    # the table: each algorithm at the largest vocabulary
    levelling = read_csv(SWEEP / "sweep-levelling-by-algorithm.csv")
    cost = read_csv(SWEEP / "sweep-training-cost-by-tokenizer.csv")
    TABLES_DIR.mkdir(exist_ok=True)
    save_table(table_rows(values, levelling, cost), TABLES_DIR / f"{METRICS_TABLE}.csv")


if __name__ == "__main__":
    main()
