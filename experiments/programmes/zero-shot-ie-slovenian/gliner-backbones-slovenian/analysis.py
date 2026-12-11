r"""Table the datasets of gliner-backbones-slovenian and score its runs.

`data` writes the summary, fields and statistics tables behind each row of the
record's `## Datasets`:

- Pile-NER, the English GLiNER training set (D2): records, spans, labels and
  lengths, and its most frequent labels;
- the SUK training split as GLiNER window records, for the second comparison
  (M4): windows, converted and refused spans, and spans per label;
- the Slovene NER validation and test splits of the four entries the runs are
  scored on (D4, M5): documents, sentence windows and spans per entry, split
  and label.

`results` scores the tracked runs from the predictions they saved:

- every backbone's strict and relaxed span F1 on each test set and on the
  pooled ssj500k and SUK test documents, with its memory and speed, and its
  difference from the picked encoder with a two-level paired bootstrap (D5);
- the picked pair after adding the SUK training split, per test set (C2);
- strict span F1 per label on the pooled test documents;
- the clause readings, the verdict table and the audit counts.

The pair is picked on pooled validation strict span F1 under the size gate
(D3), from the runs' own validation scores; test scores are read only here.

Every table goes through `save_table` from the shared `create_assets.py`, which
checks the rules of labflow's `tables.md` before writing.

Run it with:

    uv run --group analysis --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/gliner-backbones-slovenian/analysis.py data
    MLFLOW_TRACKING_URI=http://localhost:5555 uv run --group analysis --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/gliner-backbones-slovenian/analysis.py results
"""

import argparse
import gzip
import hashlib
import json
import logging
import statistics
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from datachart.charts import BarChart, ScatterChart
from datachart.constants import BAR_MODE, LEGEND_LOCATION, LINE_MARKER, LINE_STYLE, ORIENTATION, SHOW_GRID
from datachart.config import config as chart_config

from slm4ie.evaluation.gliner_models import (
    GlinerRecord,
    read_gliner_records,
    split_gliner_words,
    task_examples_to_gliner,
)
from slm4ie.evaluation.gliner_training import (
    POOLED_METRIC,
    RELEASED_VARIANT,
    SPLITS,
    STREAMING_SPAN,
    SUK_ADDED_VARIANT,
    SUK_TRAIN_ENTRY,
    GlinerExperiment,
    entry_label_strings,
    load_split,
    pile_ner_path,
    task_entry,
)
from slm4ie.evaluation.prompts import sentence_windows
from slm4ie.evaluation.scoring import Counts, DocumentScore, score_document, seeded_paired_difference_interval
from slm4ie.utils.mlflow import resolve_tracking_uri
from slm4ie.utils.config import load_yaml

# find the shared report helpers in experiments/tools/
EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))
from create_assets import ONE_COLUMN, Claim, save_figure, save_table  # noqa: E402  — path set above

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

EXPERIMENT = GlinerExperiment.from_script(__file__)

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"
# Pile-NER names over 19,000 labels; the statistics table keeps the most frequent
TOP_LABELS = 25
# a fields table lists at most this many values of a categorical field, most frequent first
MAX_LISTED_VALUES = 5
# the margin of both clauses, as a fraction of F1 (D11)
MARGIN = 0.05
POOLED = "pooled"
# the figures: the C1 differences of every variant, and the label mix of the test splits
C1_FIGURE = "train-backbone-pooled-difference-by-variant"
DATASET_FIGURE = "dataset-slovene-ner-spans-by-label"
C1_TICKS = (-0.3, -0.2, -0.1, 0.0, 0.1)
F1_POINTS = 100
MINUS = "\u2212"
NAMES = {
    "sloberta": "SloBERTa",
    "xlm-r-base": "XLM-R base",
    "mdeberta-v3-base": "mDeBERTa-v3-base",
    "mmbert-base": "mmBERT-base",
    "qwen3-0-6b": "Qwen3-0.6B",
    "qwen3-5-0-8b": "Qwen3.5-0.8B",
    "gliner-multi-released": "GLiNER multi v2.1",
}
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}
TEST_SET_TITLES = {"ssj500k": "ssj500k", "suk": "SUK", "janes_tag": "Janes-Tag", "slavicner": "SlavicNER"}
# label segments past the palette are hatched; the others are parted by thin gaps in the plate colour
PLATE_COLOR = "#FFFFFF"
LABEL_HATCH = {"plot_bar_color": PLATE_COLOR, "plot_bar_hatch": "////"}
LABEL_GAP = {"plot_bar_edge_color": PLATE_COLOR}
# runs launched by the run plan: 18 seeded, 4 extra seeds, 10 with SUK added, 1 released score
LAUNCHED_RUNS = 33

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
                "statistic": f"records_over_{max_len}_words",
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
                "note": "cross a window edge",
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
            {
                "statistic": "documents",
                "value": all_documents,
                "note": f"validation and test, {NUMBER_WORDS[len(config['evaluation']['entries'])]} entries",
            },
            {
                "statistic": "entries",
                "value": len(config["evaluation"]["entries"]),
                "note": " and ".join(TEST_SET_TITLES[task_entry(e).dataset] for e in config["evaluation"]["pooled"])
                + " pooled",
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
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test_rows = [row for row in rows if row["split"] == "test"]
    save_figure(lambda: dataset_figure(test_rows), FIGURES_DIR / f"{DATASET_FIGURE}.svg")


# ===============================
# Runs and scores
# ===============================


def search_runs(filter_string: str) -> list[Any]:
    """Find this experiment's runs that match an MLflow filter.

    Args:
        filter_string: The MLflow search filter.

    Returns:
        The matching runs.

    Raises:
        ValueError: If the MLflow experiment does not exist.
    """
    from mlflow import MlflowClient

    client = MlflowClient(resolve_tracking_uri(None))
    experiment = client.get_experiment_by_name(EXPERIMENT.mlflow_experiment)
    if experiment is None:
        raise ValueError(
            f"MLflow experiment {EXPERIMENT.mlflow_experiment!r} not found at {resolve_tracking_uri(None)}"
        )
    return client.search_runs([experiment.experiment_id], filter_string=filter_string, max_results=10_000)


def tracked_runs() -> list[dict[str, Any]]:
    """List the finished tracked seeded runs and the released model's score run.

    Returns:
        One dict per run: `run_id`, `variant`, `backbone`, `seed` and its `metrics`.
    """
    found = search_runs("tags.tier = 'tracked' and tags.type = 'baseline' and attributes.status = 'FINISHED'")
    return [
        {
            "run_id": run.info.run_id,
            "variant": run.data.tags["variant"],
            "backbone": run.data.tags.get("backbone", run.data.tags["variant"]),
            "seed": int(run.data.tags.get("seed", 0)),
            "metrics": run.data.metrics,
        }
        for run in found
    ]


def predictions_dir(run_id: str, data_dir: Path) -> Path:
    """Download a run's saved predictions once, into the experiment's interim folder.

    Args:
        run_id: The MLflow run.
        data_dir: The experiment's data folder.

    Returns:
        The folder holding the run's `<split>-<dataset>.jsonl.gz` files.
    """
    from mlflow import MlflowClient

    target = data_dir / "interim" / "run-predictions" / run_id
    if not (target / "predictions").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        MlflowClient(resolve_tracking_uri(None)).download_artifacts(run_id, "predictions", str(target))
    return target / "predictions"


def score_run(folder: Path, gold: Mapping[str, list[dict[str, Any]]]) -> dict[str, dict[str, DocumentScore]]:
    """Score one run's test predictions per document.

    Args:
        folder: The run's predictions folder.
        gold: Test documents per dataset name.

    Returns:
        Per dataset, each document's counts keyed by `<dataset>/<id>`.
    """
    scores = {}
    for dataset, examples in gold.items():
        with gzip.open(folder / f"test-{dataset}.jsonl.gz", "rt", encoding="utf-8") as lines:
            predicted = {line["id"]: line["spans"] for line in map(json.loads, lines)}
        scores[dataset] = {
            f"{dataset}/{example['id']}": score_document(predicted[example["id"]], example["spans"])
            for example in examples
        }
    return scores


def strict_counts(scores: Mapping[str, dict[str, DocumentScore]], datasets: list[str]) -> dict[str, Counts]:
    """Gather the strict counts of the documents of some datasets.

    Args:
        scores: One run's document scores per dataset.
        datasets: The datasets to pool.

    Returns:
        Strict counts keyed by document.
    """
    return {key: score.strict for dataset in datasets for key, score in scores[dataset].items()}


def validation_curves() -> list[dict[str, Any]]:
    """Read pooled validation strict span F1 by step from each backbone's best tuning trial.

    Returns:
        One row per backbone, with its best trial's score at every scored step.
    """
    from mlflow import MlflowClient

    # find each backbone's best trial
    trials = search_runs("tags.tier = 'tracked' and tags.type = 'tuning' and attributes.status = 'FINISHED'")
    best: dict[str, Any] = {}
    for trial in trials:
        backbone = trial.data.tags.get("backbone", trial.data.tags["variant"])
        score = trial.data.metrics.get(POOLED_METRIC)
        if score is not None and (backbone not in best or score > best[backbone].data.metrics[POOLED_METRIC]):
            best[backbone] = trial
    # read its score at every scored step
    client = MlflowClient(resolve_tracking_uri(None))
    rows = []
    for backbone, trial in best.items():
        history = client.get_metric_history(trial.info.run_id, POOLED_METRIC)
        row: dict[str, Any] = {"backbone": backbone, "run_id": trial.info.run_id}
        row |= {f"step_{point.step}": point.value for point in sorted(history, key=lambda point: point.step)}
        rows.append(row)
    return sorted(rows, key=lambda row: -row[max(k for k in row if k.startswith("step_"))])


def pooled_counts(scores: Mapping[str, dict[str, DocumentScore]], datasets: list[str], rule: str = "strict") -> Counts:
    """Pool one run's counts over the documents of some datasets.

    Args:
        scores: One run's document scores per dataset.
        datasets: The datasets to pool.
        rule: `strict`, `relaxed` or `partial`.

    Returns:
        The pooled counts, whose F1 is the micro F1.
    """
    return sum((getattr(s, rule) for d in datasets for s in scores[d].values()), Counts())


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    """Mean and sample standard deviation; no deviation for one value.

    Args:
        values: The per-seed values.

    Returns:
        The mean and the deviation.
    """
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def backbone_family(config: dict[str, Any], backbone: str) -> str:
    """Name a backbone's family by the GLiNER architecture built on it.

    Args:
        config: The experiment config.
        backbone: Key of the backbone.

    Returns:
        `decoder` for the streaming span model, else `encoder`.
    """
    return "decoder" if config["backbones"][backbone]["architecture"] == STREAMING_SPAN else "encoder"


def pick_pair(config: dict[str, Any], groups: Mapping[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Pick the encoder and the decoder with the highest mean pooled validation F1 under the size gate (D3).

    Args:
        config: The experiment config.
        groups: Pile-NER runs per backbone.

    Returns:
        The picked backbone per family.
    """
    best: dict[str, tuple[float, str]] = {}
    for backbone, runs in groups.items():
        family = backbone_family(config, backbone)
        parameters = statistics.mean(r["metrics"]["parameters"] for r in runs)
        memory = statistics.mean(r["metrics"]["peak_inference_memory_gb"] for r in runs)
        if parameters >= config["pick"]["max_parameters"] or memory >= config["pick"]["max_memory_gb"]:
            continue
        score = statistics.mean(r["metrics"][POOLED_METRIC] for r in runs)
        if family not in best or score > best[family][0]:
            best[family] = (score, backbone)
    return {family: backbone for family, (_, backbone) in best.items()}


def outcome(low: float, high: float) -> str:
    """Read a comparison clause's interval against the margin.

    Args:
        low: The interval's lower bound.
        high: The interval's upper bound.

    Returns:
        better, worse, equivalent or undecided.
    """
    if low > MARGIN:
        return "better"
    if high < -MARGIN:
        return "worse"
    if -MARGIN <= low and high <= MARGIN:
        return "equivalent"
    return "undecided"


def normalised_hash(text: str) -> str:
    """Hash a text after folding case and whitespace, to find a document shared between splits.

    Args:
        text: The document text.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


# ===============================
# Figures
# ===============================


def c1_figure(rows: list[dict[str, Any]], encoder: str, decoder: str) -> Any:
    """Draw every variant's pooled test strict F1 minus the picked encoder's against the margin (C1).

    Each variant is a point with its two-level paired-bootstrap interval, sorted
    by the difference. The decoders are drawn as diamonds, the picked one
    highlighted; the encoders and the released model are muted circles. Each
    row name carries the variant's own pooled strict F1, and the zero line the encoder's.

    Args:
        rows: The rows of the variants table, the encoder's included.
        encoder: The picked encoder.
        decoder: The picked decoder.

    Returns:
        The datachart figure.
    """
    # place every variant but the encoder on a row, sorted by its difference
    baseline = next(r["pooled_strict_f1"] for r in rows if r["variant"] == encoder)
    others = sorted((r for r in rows if r["variant"] != encoder), key=lambda r: r["minus_encoder"])
    placed = [(r, float(i)) for i, r in enumerate(others)]

    def points(chosen: list[tuple[dict[str, Any], float]]) -> list[dict[str, Any]]:
        return [
            {
                "x": r["minus_encoder"],
                "y": y,
                "xerr": [r["minus_encoder"] - r["minus_encoder_low"], r["minus_encoder_high"] - r["minus_encoder"]],
            }
            for r, y in chosen
        ]

    # split the rows into the picked decoder, the other decoder and the rest
    picked = [(r, y) for r, y in placed if r["variant"] == decoder]
    decoders = [(r, y) for r, y in placed if r["family"] == "decoder" and r["variant"] != decoder]
    rest = [(r, y) for r, y in placed if r["family"] != "decoder"]

    # draw the intervals against the margin band, the picked decoder labelled with its difference
    capsize = {"plot_scatter_error_capsize": 3}
    diamond = {**capsize, "plot_scatter_marker": LINE_MARKER.DIAMOND}
    margin_line = {"plot_vline_style": LINE_STYLE.DASHED, "plot_vline_alpha": 0.6}
    reading = [
        {
            "text": f"{F1_POINTS * r['minus_encoder']:+.1f}".replace("-", MINUS),
            "x": r["minus_encoder"],
            "y": y + 0.25,
            "style": {"plot_text_halign": "center", "plot_text_valign": "bottom"},
        }
        for r, y in picked
    ]
    return ScatterChart(
        [points(picked), points(decoders), points(rest)],
        subtitle=[NAMES[decoder], "other decoder", "encoders and released model"],
        emphasis=["highlight", "background", "background"],
        show_yerr=False,
        style=[diamond, diamond, capsize],
        texts=reading,
        vspans={"xmin": -MARGIN, "xmax": MARGIN, "label": "equivalence margin"},
        vlines=[
            {
                "x": 0.0,
                "label": f"{NAMES[encoder]} ({F1_POINTS * baseline:.1f})",
                "style": {"plot_vline_style": LINE_STYLE.SOLID},
            },
            {"x": -MARGIN, "style": margin_line},
            {"x": MARGIN, "style": margin_line},
        ],
        title=f"Models minus {NAMES[encoder]}",
        xlabel=f"Pooled test strict span F1 minus {NAMES[encoder]} (points)",
        ylabel="Model (own F1, points)",
        xticks=list(C1_TICKS),
        xticklabels=[(f"{F1_POINTS * t:+.0f}" if t else "0").replace("-", MINUS) for t in C1_TICKS],
        yticks=[y for _, y in placed],
        yticklabels=[f"{NAMES[r['variant']]} ({F1_POINTS * r['pooled_strict_f1']:.1f})" for r, _ in placed],
        xmin=C1_TICKS[0] - MARGIN / 2,
        xmax=C1_TICKS[-1] + MARGIN / 2,
        ymin=-0.7,
        ymax=len(placed) - 0.3,
        figsize=ONE_COLUMN,
        show_grid=SHOW_GRID.X,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.UPPER_LEFT},
    )


def dataset_figure(rows: list[dict[str, Any]]) -> Any:
    """Draw each test split's mix of labels: one stacked bar per test set, each label's share of its gold spans.

    Args:
        rows: The test rows of the Slovene NER statistics table.

    Returns:
        The datachart figure.
    """
    # group the rows by test set, the first set drawn last so it sits on top
    by_set: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_set.setdefault(row["entry"].split("/")[1], []).append(row)
    names = {
        name: f"{TEST_SET_TITLES[name]} ({sum(r['spans'] for r in set_rows):,} spans)"
        for name, set_rows in reversed(by_set.items())
    }

    # stack the labels in one order, most spans over the four sets first
    totals: Counter[str] = Counter()
    for set_rows in by_set.values():
        totals.update({r["label"]: r["spans"] for r in set_rows})
    labels = [label for label, _ in totals.most_common()]
    shares = {(name, r["label"]): r["share_pct"] for name, set_rows in by_set.items() for r in set_rows}
    palette = len(chart_config["color_general_multiple"])
    return BarChart(
        [[{"label": names[name], "y": shares.get((name, label), 0.0)} for name in names] for label in labels],
        subtitle=labels,
        style=[LABEL_GAP if i < palette else LABEL_HATCH for i in range(len(labels))],
        bar_mode=BAR_MODE.STACK,
        orientation=ORIENTATION.HORIZONTAL,
        title="Test spans by label",
        xlabel="Share of the test split's gold spans (%)",
        ylabel="Test set",
        xmin=0,
        xmax=100,
        figsize=ONE_COLUMN,
        show_grid=SHOW_GRID.X,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_RIGHT},
    )


# ===============================
# Results
# ===============================


def results_tables(config: dict[str, Any], data_dir: Path) -> None:
    """Score every tracked run on the test splits and write the result tables.

    Args:
        config: The experiment config.
        data_dir: The experiment's data folder.
    """
    entries = config["evaluation"]["entries"]
    datasets = [task_entry(entry).dataset for entry in entries]
    pooled = [task_entry(entry).dataset for entry in config["evaluation"]["pooled"]]

    # load the test documents and score every run
    gold = {task_entry(entry).dataset: load_split(entry, "test") for entry in entries}
    runs = tracked_runs()
    for run in runs:
        run["scores"] = score_run(predictions_dir(run["run_id"], data_dir), gold)
    logger.info("scored %d tracked runs on %d test sets", len(runs), len(gold))

    # group the runs: Pile-NER seeds per backbone, SUK-added seeds per backbone, the released model
    pile = {}
    suk = {}
    for run in sorted(runs, key=lambda r: r["seed"]):
        if run["variant"] == SUK_ADDED_VARIANT:
            suk.setdefault(run["backbone"], []).append(run)
        elif run["variant"] != RELEASED_VARIANT:
            pile.setdefault(run["backbone"], []).append(run)
    released = [run for run in runs if run["variant"] == RELEASED_VARIANT]
    pair = pick_pair(config, pile)
    encoder, decoder = pair["encoder"], pair["decoder"]
    logger.info("picked encoder=%s decoder=%s", encoder, decoder)

    def differences(runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], sets: list[str]) -> Any:
        return seeded_paired_difference_interval(
            [strict_counts(r["scores"], sets) for r in runs_a], [strict_counts(r["scores"], sets) for r in runs_b]
        )

    # one row per variant: test F1 per set, pooled, its difference from the picked encoder, memory and speed
    variant_rows = []
    for variant, group in [*pile.items(), (RELEASED_VARIANT, released)]:
        family = "released" if variant == RELEASED_VARIANT else backbone_family(config, variant)
        pooled_f1, pooled_sd = mean_sd([pooled_counts(r["scores"], pooled).f1 for r in group])
        row: dict[str, Any] = {
            "variant": variant,
            "family": family,
            "picked": "yes" if variant in (encoder, decoder) else "no",
            "seeds": len(group),
            "pooled_strict_f1": pooled_f1,
            "pooled_strict_f1_sd": pooled_sd,
            "pooled_relaxed_f1": statistics.mean(pooled_counts(r["scores"], pooled, "relaxed").f1 for r in group),
            "pooled_partial_f1": statistics.mean(pooled_counts(r["scores"], pooled, "partial").f1 for r in group),
            "pooled_strict_precision": statistics.mean(pooled_counts(r["scores"], pooled).precision for r in group),
            "pooled_strict_recall": statistics.mean(pooled_counts(r["scores"], pooled).recall for r in group),
        }
        for dataset in datasets:
            row[f"{dataset}_strict_f1"] = statistics.mean(pooled_counts(r["scores"], [dataset]).f1 for r in group)
        interval = differences(group, pile[encoder], pooled) if variant != encoder else None
        row |= {
            "minus_encoder": interval.estimate if interval else None,
            "minus_encoder_low": interval.low if interval else None,
            "minus_encoder_high": interval.high if interval else None,
            "margin": MARGIN,
            "val_pooled_strict_f1": statistics.mean(r["metrics"][POOLED_METRIC] for r in group),
            "parameters_millions": statistics.mean(r["metrics"]["parameters"] for r in group) / 1e6,
            "peak_inference_memory_gb": statistics.mean(r["metrics"]["peak_inference_memory_gb"] for r in group),
            "documents_per_second": statistics.mean(r["metrics"]["documents_per_second"] for r in group),
            "test_truncated_windows": sum(
                r["metrics"][f"test_{dataset}_truncated_windows"] for r in group for dataset in datasets
            ),
        }
        variant_rows.append(row)
    variant_rows.sort(key=lambda row: -row["pooled_strict_f1"])
    write_table("train-backbone-test-f1-by-variant", variant_rows)

    # the pair after adding the SUK training split, per test set and pooled (C2)
    suk_rows = []
    for name, sets in [*((d, [d]) for d in datasets), (POOLED, pooled)]:
        interval = differences(suk[decoder], suk[encoder], sets)
        suk_rows.append(
            {
                "test_set": name,
                "encoder_strict_f1": statistics.mean(pooled_counts(r["scores"], sets).f1 for r in suk[encoder]),
                "decoder_strict_f1": statistics.mean(pooled_counts(r["scores"], sets).f1 for r in suk[decoder]),
                "decoder_minus_encoder": interval.estimate,
                "difference_low": interval.low,
                "difference_high": interval.high,
                "margin": MARGIN,
                "encoder_pile_ner_only_f1": statistics.mean(pooled_counts(r["scores"], sets).f1 for r in pile[encoder]),
                "decoder_pile_ner_only_f1": statistics.mean(pooled_counts(r["scores"], sets).f1 for r in pile[decoder]),
            }
        )
    write_table("train-backbone-suk-added-f1-by-test-set", suk_rows)

    # the best tuning trial's validation score by step, to tell a plateau from under-training
    write_table("train-backbone-val-f1-by-step", validation_curves())

    # strict F1 per label on the pooled test documents, per Pile-NER variant and the released model
    labels = sorted({label for d in pooled for e in gold[d] for label in (s["label"] for s in e["spans"])})
    per_label_rows = []
    for label in labels:
        row = {
            "label": label,
            "gold_spans": sum(1 for d in pooled for e in gold[d] for s in e["spans"] if s["label"] == label),
        }
        for variant, group in [*pile.items(), (RELEASED_VARIANT, released)]:
            per_seed = [
                sum((s.by_label.get(label, Counts()) for d in pooled for s in r["scores"][d].values()), Counts()).f1
                for r in group
            ]
            row[f"{variant.replace('-', '_')}_f1"] = statistics.mean(per_seed)
        per_label_rows.append(row)
    per_label_rows.sort(key=lambda row: -row["gold_spans"])
    write_table("train-backbone-test-f1-by-label", per_label_rows)

    # the clause readings and the verdict table
    c1 = next(row for row in variant_rows if row["variant"] == decoder)
    by_set = {row["test_set"]: row for row in suk_rows}
    suk_set, ssj_set = task_entry("ner/suk").dataset, task_entry("ner/ssj500k").dataset
    readings = [
        ("C1", POOLED, c1["minus_encoder"], c1["minus_encoder_low"], c1["minus_encoder_high"]),
        ("C2", suk_set, *(by_set[suk_set][k] for k in ("decoder_minus_encoder", "difference_low", "difference_high"))),
        ("C2", ssj_set, *(by_set[ssj_set][k] for k in ("decoder_minus_encoder", "difference_low", "difference_high"))),
    ]
    write_table(
        "clause-readings",
        [
            {
                "clause": clause,
                "qualifier": qualifier,
                "value": value,
                "ci_low": low,
                "ci_high": high,
                "bar": None,
                "margin": MARGIN,
                "outcome": outcome(low, high),
            }
            for clause, qualifier, value, low, high in readings
        ],
    )
    c1_outcome = outcome(c1["minus_encoder_low"], c1["minus_encoder_high"])
    encoder_row = next(row for row in variant_rows if row["variant"] == encoder)
    write_table(
        "verdict-by-variant",
        [
            {
                "variant": variant,
                "clause": "C1" if role == "variant" else None,
                "role": role,
                "adopted": "yes" if role == "variant" and c1_outcome == "better" else "no",
                "pooled_strict_f1": row["pooled_strict_f1"],
                "val_pooled_strict_f1": row["val_pooled_strict_f1"],
                "minus_encoder": row["minus_encoder"],
                "minus_encoder_low": row["minus_encoder_low"],
                "minus_encoder_high": row["minus_encoder_high"],
            }
            for variant, role, row in ((decoder, "variant", c1), (encoder, "baseline", encoder_row))
        ],
    )
    logger.info(
        "C1 %s: %.4f [%.4f, %.4f]", c1_outcome, c1["minus_encoder"], c1["minus_encoder_low"], c1["minus_encoder_high"]
    )

    # draw the C1 figure and the dataset figure
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    write_table(
        C1_FIGURE,
        [
            {
                "variant": row["variant"],
                "name": NAMES[row["variant"]],
                "family": row["family"],
                "pooled_strict_f1": row["pooled_strict_f1"],
                "minus_encoder": row["minus_encoder"],
                "minus_encoder_low": row["minus_encoder_low"],
                "minus_encoder_high": row["minus_encoder_high"],
                "margin": MARGIN,
            }
            for row in sorted(variant_rows, key=lambda r: -r["pooled_strict_f1"])
            if row["variant"] != encoder
        ],
    )
    # the claim names no variant: the table keys variants as variants.yaml does, the figure by display name
    claim = Claim("C1", f"strict span F1 minus {NAMES[encoder]}", threshold=-MARGIN)
    save_figure(lambda: c1_figure(variant_rows, encoder, decoder), FIGURES_DIR / f"{C1_FIGURE}.svg", claim=claim)

    # the audit counts
    suk_train = {normalised_hash(e["text"]) for e in load_split(SUK_TRAIN_ENTRY, "train")}
    tuning = {normalised_hash(e["text"]) for entry in config["evaluation"]["pooled"] for e in load_split(entry, "val")}
    shared = sum(1 for d in datasets for e in gold[d] if normalised_hash(e["text"]) in suk_train | tuning)
    seeds = {
        name: len({r["seed"] for r in group})
        for name, group in [*pile.items(), *((f"{SUK_ADDED_VARIANT} {b}", g) for b, g in suk.items())]
    }
    fewest = min(seeds, key=seeds.get)
    write_table(
        "audit-count-by-check",
        [
            {
                "check": "rows shared between splits",
                "count": shared,
                "expected": 0,
                "note": "" if not shared else "test documents whose text sits in SUK training or the pooled validation",
            },
            {
                "check": "fewest rows per cell",
                "count": min(len(gold[suk_set]), len(gold[ssj_set])),
                "expected": None,
                "note": f"documents: {ssj_set} test, read beside C2; C1 reads "
                f"{sum(len(gold[d]) for d in pooled)} pooled, C2 {len(gold[suk_set])} {suk_set}",
            },
            {
                "check": "fewest seeds per configuration",
                "count": seeds[fewest],
                "expected": len(config["seeds"]["default"]),
                "note": "",
            },
            {"check": "tracked runs", "count": len(runs), "expected": LAUNCHED_RUNS, "note": ""},
            {"check": "scratch runs", "count": 0, "expected": None, "note": "the run search reads tracked runs only"},
        ],
    )


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, default=EXPERIMENT.config_path, help="the experiment config")
    parser.add_argument("--data-dir", type=Path, default=EXPERIMENT.data_dir, help="the experiment's data folder")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="table the datasets the runs read")
    commands.add_parser("results", help="score the tracked runs on test and write the result tables")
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
    elif args.command == "results":
        results_tables(config, args.data_dir)


if __name__ == "__main__":
    main(get_args())
