r"""Draw the At a glance figure and table of the Slovene encoders programme.

The programme asks whether a small encoder pretrained on Slovene alone beats
the existing Slovene and multilingual encoders on Slovene tasks. This script
shows the bar the project's encoder must clear and where that encoder stands,
read from committed tables, never from MLflow:

- `gliner-backbones-slovenian`, in the zero-shot extraction programme: the
  existing encoders fine-tuned under one protocol, as GLiNER backbones trained
  on English Pile-NER, scored on the four Slovene NER test sets;
- `modernbert-pilot-slovenian`: the project's ModernBERT-base pilot, its
  pretraining tokens and final masked-token loss with its bootstrap interval.

It writes:

- `figures/encoder-ner-strict-f1-by-encoder.svg`: each encoder's strict span F1
  on each test set as one row of dots, the pilot's row empty until it is scored;
- `tables/encoder-scores-by-encoder.csv`: each encoder's origin, pretraining
  text, NER score pooled over the ssj500k and SUK test documents with its spread
  across seeds, and, for the pilot, its pretraining tokens and final loss.

Run it from the repo root:

    uv run --group analysis python experiments/programmes/slovene-encoders/analysis.py
"""

import csv
import sys
from pathlib import Path
from typing import Any

from datachart.charts import ScatterChart
from datachart.constants import LEGEND_LOCATION, SHOW_GRID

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
BACKBONES = HERE.parent / "zero-shot-ie-slovenian" / "2026-11-30-gliner-backbones-slovenian" / "tables"
PILOT = HERE / "2026-11-26-modernbert-pilot-slovenian" / "tables"
PILOT_GLINER = HERE / "2026-12-11-modernbert-gliner-slovenian" / "tables"
NER_FIGURE = "encoder-ner-strict-f1-by-encoder"
SCORES_TABLE = "encoder-scores-by-encoder"

# the existing encoders: the backbone variant, its name and the text it was pretrained on
ENCODERS = {
    "sloberta": ("SloBERTa", "Slovene"),
    "xlm-r-base": ("XLM-R base", "100 languages"),
    "mmbert-base": ("mmBERT base", "over 1,800 languages"),
    "mdeberta-v3-base": ("mDeBERTa-v3 base", "100 languages"),
}
PILOT_VARIANT = "modernbert-pilot"
PILOT_NAME = "ModernBERT-base pilot"
PILOT_TEXT = "the curated Slovene corpus"
ESTABLISHED = "existing encoder"
OURS = "pretrained in the project"

# the four Slovene NER test sets and their names on the figure
TEST_SETS = ("ssj500k", "suk", "janes_tag", "slavicner")
TEST_SET_NAMES = {"ssj500k": "ssj500k", "suk": "SUK", "janes_tag": "Janes-Tag (social media)", "slavicner": "SlavicNER"}
F1_POINTS = 100
F1_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ROW_PAD = 0.5

# ===============================
# Helpers
# ===============================


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read one committed table as a list of rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def ner_figure(variants: dict[str, dict[str, str]]) -> Any:
    """Draw each encoder's strict span F1 on each test set as one row of dots.

    Args:
        variants: The scored encoder rows by variant, including the ModernBERT pilot.

    Returns:
        The datachart figure.
    """
    names = {**{v: name for v, (name, _) in ENCODERS.items()}, PILOT_VARIANT: PILOT_NAME}
    order = sorted(names, key=lambda v: -float(variants[v]["pooled_strict_f1"]))
    labels = [names[v] for v in order]
    top = len(labels) - 1

    # one series per test set, one dot per scored encoder
    series = [
        [{"x": float(variants[v][f"{t}_strict_f1"]), "y": top - i} for i, v in enumerate(order)] for t in TEST_SETS
    ]
    return ScatterChart(
        series,
        subtitle=[TEST_SET_NAMES[t] for t in TEST_SETS],
        title="NER score by encoder",
        xlabel="Strict span F1 (points) of a GLiNER model on the encoder",
        ylabel="Encoder",
        xticks=list(F1_TICKS),
        xticklabels=[f"{F1_POINTS * x:.0f}" for x in F1_TICKS],
        xmin=F1_TICKS[0],
        xmax=F1_TICKS[-1],
        yticks=list(range(len(labels))),
        yticklabels=list(reversed(labels)),
        ymin=-ROW_PAD * 2,
        ymax=top + ROW_PAD * 2,
        figsize=ONE_COLUMN,
        show_grid=SHOW_GRID.X,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_TOP, "ncols": 2},
    )


def table_rows(variants: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    """One row per encoder: the existing ones best pooled score first, then the pilot.

    Args:
        variants: The backbone experiment's rows by variant.

    Returns:
        The table's rows.
    """
    # the existing encoders, as GLiNER backbones
    rows: list[dict[str, object]] = []
    for variant in sorted(ENCODERS, key=lambda v: -float(variants[v]["pooled_strict_f1"])):
        row = variants[variant]
        name, text = ENCODERS[variant]
        rows.append(
            {
                "encoder": name,
                "origin": ESTABLISHED,
                "pretraining_text": text,
                "pretraining_tokens_billion": None,
                "ner_pooled_strict_f1": float(row["pooled_strict_f1"]),
                "ner_pooled_strict_f1_sd": float(row["pooled_strict_f1_sd"]),
                "seeds": int(row["seeds"]),
                "final_masked_token_loss": None,
                "final_masked_token_loss_low": None,
                "final_masked_token_loss_high": None,
            }
        )

    # the pilot: pretrained and scored as a GLiNER backbone
    (loss,) = read_csv(PILOT / "bootstrap-final-loss.csv")
    tokens = float(read_csv(PILOT / "run-eval.csv")[-1]["tokens_b"])
    pilot = variants[PILOT_VARIANT]
    rows.append(
        {
            "encoder": PILOT_NAME,
            "origin": OURS,
            "pretraining_text": PILOT_TEXT,
            "pretraining_tokens_billion": tokens,
            "ner_pooled_strict_f1": float(pilot["pooled_strict_f1"]),
            "ner_pooled_strict_f1_sd": float(pilot["pooled_strict_f1_sd"]),
            "seeds": int(pilot["seeds"]),
            "final_masked_token_loss": float(loss["loss"]),
            "final_masked_token_loss_low": float(loss["ci_low"]),
            "final_masked_token_loss_high": float(loss["ci_high"]),
        }
    )
    return rows


# ===============================
# Main
# ===============================


def main() -> None:
    """Write the programme's At a glance figure and table."""
    variants = {r["variant"]: r for r in read_csv(BACKBONES / "train-backbone-test-f1-by-variant.csv")}
    pilot_rows = {r["variant"]: r for r in read_csv(PILOT_GLINER / "train-backbone-test-f1-by-variant.csv")}
    variants[PILOT_VARIANT] = pilot_rows[PILOT_VARIANT]

    # the figure: each encoder's NER score per test set
    FIGURES_DIR.mkdir(exist_ok=True)
    save_figure(lambda: ner_figure(variants), FIGURES_DIR / f"{NER_FIGURE}.svg")

    # the table: each encoder's origin, score and, for the pilot, its loss
    TABLES_DIR.mkdir(exist_ok=True)
    save_table(table_rows(variants), TABLES_DIR / f"{SCORES_TABLE}.csv")


if __name__ == "__main__":
    main()
