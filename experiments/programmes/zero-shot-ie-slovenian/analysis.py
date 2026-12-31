r"""Draw the At a glance figure and table of the zero-shot Slovene extraction programme.

The programme asks whether a model under one billion parameters, in 8 GiB of
GPU memory, comes within reach of frontier LLMs on Slovene information
extraction. This script puts every model its experiments scored side by side,
read from the members' committed tables, never from MLflow:

- `ie-benchmark-slovenian`: Claude and the open LLMs on one local GPU, zero-shot,
  per test set, with peak GPU memory, parameters and the Claude cost;
- `gliner-backbones-slovenian`: the GLiNER models built on each backbone, trained
  on English Pile-NER, the SloBERTa one also with the SUK training split, and
  the public multilingual GLiNER as released.

It writes:

- `tables/ner-strict-f1-by-model.csv`: one row per model, its origin, size,
  memory, strict span F1 on each of the four Slovene NER test sets, their mean
  and, for Claude, the cost per 1,000 documents;
- `figures/ner-strict-f1-by-model.svg`: every model's strict span F1 on each
  test set as one row of dots, grouped by origin, its peak GPU memory in its
  label.

Both experiments score the same test documents. The LLMs read label
descriptions and 2,000-character windows, the GLiNER models label names and
1,000-character windows (gliner-backbones-slovenian, D9).

Run it from the repo root:

    uv run --group analysis python experiments/programmes/zero-shot-ie-slovenian/analysis.py
"""

import csv
import statistics
import sys
from pathlib import Path
from typing import Any

from datachart.charts import ScatterChart
from datachart.constants import SHOW_GRID
from datachart_themes.slm4ie import BASELINE

# find the shared report helpers in experiments/tools/, or in experiments/ itself
EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))
from create_assets import FULL_WIDTH, save_figure, save_table  # noqa: E402  — path set above

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"
BENCHMARK = HERE / "2026-11-06-ie-benchmark-slovenian" / "tables"
BACKBONES = HERE / "2026-11-30-gliner-backbones-slovenian" / "tables"
STEM = "ner-strict-f1-by"

# the four Slovene NER test sets, by their name in each experiment's tables
TEST_SETS = ("ssj500k", "suk", "janes_tag", "slavicner")
BENCHMARK_TEST_SET = {"ssj500k": "ssj500k", "suk": "suk", "janes_tag": "janes-tag", "slavicner": "slavicner"}

FRONTIER = "frontier LLM, API"
OPEN_LLM = "open LLM"
RELEASED = "public GLiNER"
OURS = "project GLiNER"
ENGLISH = "Pile-NER"
ENGLISH_AND_SUK = "Pile-NER + SUK"

# each GLiNER variant of gliner-backbones-slovenian → its display name
GLINER_NAMES = {
    "sloberta": "GLiNER on SloBERTa",
    "xlm-r-base": "GLiNER on XLM-R base",
    "mdeberta-v3-base": "GLiNER on mDeBERTa-v3",
    "mmbert-base": "GLiNER on mmBERT",
    "qwen3-5-0-8b": "GLiNER on Qwen3.5 0.8B",
    "qwen3-0-6b": "GLiNER on Qwen3 0.6B",
    "gliner-multi-released": "GLiNER multi, released",
}
SUK_TRAINED = "GLiNER on SloBERTa + SUK"
# the Claude model ids of the cost table → the display names of the score table
CLAUDE_NAMES = {
    "claude-opus-5-5": "Claude Opus",
    "claude-sonnet-5-5": "Claude Sonnet",
    "claude-haiku-5-5": "Claude Haiku",
}
DOCUMENTS_PER_COST = 1000
MILLIONS_PER_BILLION = 1000

# the figure: origins top to bottom, test set names, the F1 axis and the band under the project's rows
ORIGINS = (FRONTIER, OPEN_LLM, RELEASED, OURS)
TEST_SET_NAMES = {"ssj500k": "ssj500k", "suk": "SUK", "janes_tag": "Janes-Tag (social media)", "slavicner": "SlavicNER"}
F1_POINTS = 100
F1_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ROW_PAD = 0.5
OURS_BAND_COLOR = BASELINE
OURS_BAND_ALPHA = 0.10
# the band is named at its top left, inside it
BAND_NAME_X = 0.01
BAND_NAME_DROP = 0.1

# ===============================
# Helpers
# ===============================


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read one committed table as a list of rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def benchmark_rows() -> list[dict[str, Any]]:
    """One row per LLM ie-benchmark-slovenian scored on all four test sets.

    Returns:
        Rows with the model, its origin, size, memory, the four test-set
        scores and, for Claude, the cost per 1,000 documents over all four.
    """
    # strict span F1 per model and test set
    scores: dict[str, dict[str, float]] = {}
    origins: dict[str, str] = {}
    for row in read_csv(BENCHMARK / "benchmark-models-test-strict-f1-by-test-set.csv"):
        scores.setdefault(row["variant"], {})[row["test_set"]] = float(row["strict_f1"])
        origins[row["variant"]] = FRONTIER if row["model_source"] == "claude" else OPEN_LLM

    # size, memory and cost
    parameters = {
        r["variant"]: float(r["parameters_billion"])
        for r in read_csv(BENCHMARK / "benchmark-models-strict-f1-by-parameters.csv")
    }
    memory = {
        r["variant"]: float(r["peak_gpu_memory_gib"])
        for r in read_csv(BENCHMARK / "benchmark-models-strict-f1-by-memory.csv")
    }
    spend: dict[str, list[float]] = {}
    for r in read_csv(BENCHMARK / "benchmark-models-claude-cost-by-test-set.csv"):
        totals = spend.setdefault(CLAUDE_NAMES[r["model"]], [0.0, 0.0])
        totals[0] += float(r["cost_usd"])
        totals[1] += int(r["documents"])

    # keep the models scored on every test set
    rows = []
    for model, by_set in scores.items():
        if len(by_set) < len(TEST_SETS):
            continue
        cost = spend.get(model)
        rows.append(
            {
                "model": model,
                "origin": origins[model],
                "training_data": "",
                "parameters_billion": parameters.get(model),
                "peak_gpu_memory_gib": memory.get(model),
                **{f"{t}_strict_f1": by_set[BENCHMARK_TEST_SET[t]] for t in TEST_SETS},
                "cost_per_1000_documents_usd": DOCUMENTS_PER_COST * cost[0] / cost[1] if cost else None,
            }
        )
    return rows


def gliner_rows() -> list[dict[str, Any]]:
    """One row per GLiNER model gliner-backbones-slovenian scored, the SUK-trained SloBERTa one included."""
    rows = []
    variants = {r["variant"]: r for r in read_csv(BACKBONES / "train-backbone-test-f1-by-variant.csv")}
    for variant, row in variants.items():
        rows.append(
            {
                "model": GLINER_NAMES[variant],
                "origin": RELEASED if row["family"] == "released" else OURS,
                "training_data": ENGLISH,
                "parameters_billion": float(row["parameters_millions"]) / MILLIONS_PER_BILLION,
                "peak_gpu_memory_gib": float(row["peak_inference_memory_gb"]),
                **{f"{t}_strict_f1": float(row[f"{t}_strict_f1"]) for t in TEST_SETS},
                "cost_per_1000_documents_usd": None,
            }
        )

    # the SloBERTa model trained again with the SUK training split, at the same size
    added = {
        r["test_set"]: float(r["encoder_strict_f1"])
        for r in read_csv(BACKBONES / "train-backbone-suk-added-f1-by-test-set.csv")
    }
    sloberta = variants["sloberta"]
    rows.append(
        {
            "model": SUK_TRAINED,
            "origin": OURS,
            "training_data": ENGLISH_AND_SUK,
            "parameters_billion": float(sloberta["parameters_millions"]) / MILLIONS_PER_BILLION,
            "peak_gpu_memory_gib": float(sloberta["peak_inference_memory_gb"]),
            **{f"{t}_strict_f1": added[t] for t in TEST_SETS},
            "cost_per_1000_documents_usd": None,
        }
    )
    return rows


def with_mean(row: dict[str, Any]) -> dict[str, Any]:
    """The row with the mean, lowest and highest of its four test-set scores."""
    values = [row[f"{t}_strict_f1"] for t in TEST_SETS]
    return row | {"mean_strict_f1": statistics.mean(values), "min_strict_f1": min(values), "max_strict_f1": max(values)}


def scores_figure(rows: list[dict[str, Any]]) -> Any:
    """Draw every model's strict span F1 on each test set as one row of dots, grouped by origin.

    The rows run from Claude at the top, through the open LLMs and the public
    GLiNER, to the project's GLiNER models at the bottom, each group best mean
    first. A row's label carries the model's peak GPU memory, or `hosted`.
    One series per test set, so the legend names the dot colours. The
    project's rows sit on a shaded band.

    Args:
        rows: The table's rows, with their mean score.

    Returns:
        The datachart figure.
    """
    # the rows top to bottom: by origin, then best mean first
    ordered = sorted(rows, key=lambda r: (ORIGINS.index(r["origin"]), -r["mean_strict_f1"]))
    top = len(ordered) - 1

    def label(row: dict[str, Any]) -> str:
        memory = row["peak_gpu_memory_gib"]
        name = f"{row['model']} (supervised)" if row["model"] == SUK_TRAINED else row["model"]
        return f"{name} ({f'{memory:.1f} GiB' if memory is not None else 'hosted'})"

    # one series per test set, one dot per model
    series = [[{"x": row[f"{t}_strict_f1"], "y": top - i} for i, row in enumerate(ordered)] for t in TEST_SETS]

    # subtle horizontal dividers between origin groups
    dividers = [
        {"y": top - i + ROW_PAD, "style": {"plot_hline_color": BASELINE, "plot_hline_width": 0.6}}
        for i in range(1, len(ordered))
        if ordered[i]["origin"] != ordered[i - 1]["origin"]
    ]

    # shade the project's rows, half a row beyond each end
    ours = [top - i for i, row in enumerate(ordered) if row["origin"] == OURS]
    band = {
        "ymin": min(ours) - ROW_PAD,
        "ymax": max(ours) + ROW_PAD,
        "style": {"plot_hspan_color": OURS_BAND_COLOR, "plot_hspan_alpha": OURS_BAND_ALPHA},
    }
    return ScatterChart(
        series,
        subtitle=[TEST_SET_NAMES[t] for t in TEST_SETS],
        hspans=band,
        hlines=dividers,
        texts={
            "text": "trained in the project",
            "x": BAND_NAME_X,
            "y": max(ours) + ROW_PAD - BAND_NAME_DROP,
            "style": {"plot_text_halign": "left", "plot_text_valign": "top"},
        },
        title="NER score by model",
        xlabel="Strict span F1 (points) on each Slovene NER test set",
        ylabel="Model (peak GPU memory)",
        xticks=list(F1_TICKS),
        xticklabels=[f"{F1_POINTS * x:.0f}" for x in F1_TICKS],
        xmin=F1_TICKS[0],
        xmax=F1_TICKS[-1],
        yticks=list(range(len(ordered))),
        yticklabels=[label(row) for row in reversed(ordered)],
        ymin=-ROW_PAD * 2,
        ymax=top + ROW_PAD * 2,
        figsize=FULL_WIDTH,
        show_grid=SHOW_GRID.X,
        show_legend=True,
    )


# ===============================
# Main
# ===============================


def main() -> None:
    """Write the programme's At a glance table and figure."""
    # gather every model, best mean first
    rows = sorted((with_mean(r) for r in benchmark_rows() + gliner_rows()), key=lambda r: -r["mean_strict_f1"])

    # the table: every model, without the helper columns of the figure
    columns = [
        "model",
        "origin",
        "training_data",
        "parameters_billion",
        "peak_gpu_memory_gib",
        *(f"{t}_strict_f1" for t in TEST_SETS),
        "mean_strict_f1",
        "cost_per_1000_documents_usd",
    ]
    TABLES_DIR.mkdir(exist_ok=True)
    save_table([{c: r[c] for c in columns} for r in rows], TABLES_DIR / f"{STEM}-model.csv", columns=columns)

    # the figure: every model's score on each test set
    FIGURES_DIR.mkdir(exist_ok=True)
    save_figure(lambda: scores_figure(rows), FIGURES_DIR / f"{STEM}-model.svg", width="full-width")


if __name__ == "__main__":
    main()
