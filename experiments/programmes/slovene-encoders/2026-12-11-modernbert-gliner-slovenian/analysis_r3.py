r"""Read round R3 of modernbert-gliner-slovenian: SlavicNER prompted with SUK's labels.

Round R3 re-predicted the fifteen models round R2 trained with the SUK
training split, with SlavicNER prompted by SUK's five label strings in place
of its own (D9, M7). This script scores each re-predicted model's SlavicNER
test predictions at the threshold round 2 picked for the model it re-predicts,
beside that model's own SlavicNER predictions, and writes:

- each SUK-trained variant's SlavicNER person F1 under each label list, with
  its spread across seeds, and the pilot minus SloBERTa under SUK's labels
  with its paired interval (C5);
- strict span F1 per label on SlavicNER for the four variants;
- each model's person scores under each label list, with its person recall at
  the prediction floor, to tell persons never predicted from persons scored
  under the threshold.

Its clause and audit rows go back to `analysis.py`, which writes the shared
tables; run that script, which runs this one:

    MLFLOW_TRACKING_URI=http://localhost:5555 uv run --group analysis --group evaluation \
        python experiments/programmes/slovene-encoders/2026-12-11-modernbert-gliner-slovenian/analysis.py
"""

import math
import statistics
from typing import Any

from analysis import EXPERIMENT, clause_row, label_rows, logger, write_table

# found on the path analysis.py sets for experiments/tools/
from analysis_helpers import mean_sd, predictions_dir, score_predictions, seeded_runs
from analysis_r2 import PILOT_SUK, REFERENCE_SUK, SAME_SCORE, SLAVICNER, source_metric

from slm4ie.evaluation.gliner_training import POOLED_METRIC
from slm4ie.evaluation.scoring import Counts, DocumentScore, seeded_paired_difference_interval

# ===============================
# Defaults
# ===============================

# the re-prediction set of round 3, the suffix of its variants (D9)
PROMPT_SET = "suk-prompt"
PILOT_PROMPT = f"{PILOT_SUK}-{PROMPT_SET}"
REFERENCE_PROMPT = f"{REFERENCE_SUK}-{PROMPT_SET}"
# each re-predicted variant beside the variant whose models it re-predicts
PAIRS = {PILOT_PROMPT: PILOT_SUK, REFERENCE_PROMPT: REFERENCE_SUK}
PERSON = "PER"
# each variant's SlavicNER label list, in the order of the round's table rows
LABEL_LISTS = {PILOT_PROMPT: "SUK's", REFERENCE_PROMPT: "SUK's", PILOT_SUK: "SlavicNER's", REFERENCE_SUK: "SlavicNER's"}
# the runs the round's run plan launched: ten pilot and five SloBERTa models
LAUNCHED_RUNS = 15

# ===============================
# Helpers
# ===============================


def person_counts(scores: dict[str, dict[str, DocumentScore]]) -> dict[str, Counts]:
    """Read strict counts on SlavicNER's persons, per test document.

    Args:
        scores: One run's document scores per dataset.

    Returns:
        The person counts keyed by document.
    """
    return {key: score.by_label.get(PERSON, Counts()) for key, score in scores[SLAVICNER].items()}


def prompted_runs(
    groups: dict[str, list[dict[str, Any]]], gold: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    """Score each round-3 run's SlavicNER test predictions at its source model's round-2 threshold.

    Args:
        groups: Round 2's runs of each variant, each with its picked threshold.
        gold: SlavicNER's test documents under its dataset name.

    Returns:
        The round-3 runs of each variant, sorted by seed, each with its threshold and document scores.
    """
    thresholds = {run["run_id"]: run["threshold"] for variant in PAIRS.values() for run in groups[variant]}
    prompted: dict[str, list[dict[str, Any]]] = {}
    for run in seeded_runs(EXPERIMENT.mlflow_experiment):
        if run["variant"] not in PAIRS:
            continue
        run["threshold"] = thresholds[run["params"]["source_run_id"]]
        folder = predictions_dir(run["run_id"], EXPERIMENT.data_dir)
        run["scores"] = score_predictions(folder, gold, "test", run["threshold"])
        prompted.setdefault(run["variant"], []).append(run)
    for runs in prompted.values():
        runs.sort(key=lambda run: run["seed"])
    logger.info("round 3 scored %s", {variant: len(runs) for variant, runs in prompted.items()})
    return prompted


def person_rows(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Build one row per variant: SlavicNER person F1 under its label list, and C5's difference.

    The pilot's row under SUK's labels carries C5: its person F1 minus SloBERTa's under SUK's labels, with
    the two-level paired bootstrap over documents and seeds.

    Args:
        groups: The SUK-trained variants under SlavicNER's labels and under SUK's.

    Returns:
        The rows, SUK's label list first, the pilot before SloBERTa.
    """
    persons = {variant: [person_counts(run["scores"]) for run in runs] for variant, runs in groups.items()}
    rows = []
    for variant in LABEL_LISTS:
        totals = [sum(counts.values(), Counts()) for counts in persons[variant]]
        f1, sd = mean_sd([total.f1 for total in totals])
        interval = (
            seeded_paired_difference_interval(persons[PILOT_PROMPT], persons[REFERENCE_PROMPT])
            if variant == PILOT_PROMPT
            else None
        )
        rows.append(
            {
                "variant": variant,
                "label_list": LABEL_LISTS[variant],
                "seeds": len(totals),
                "person_strict_f1": f1,
                "person_strict_f1_sd": sd,
                "person_strict_precision": statistics.mean(total.precision for total in totals),
                "person_strict_recall": statistics.mean(total.recall for total in totals),
                "minus_reference": interval.estimate if interval else None,
                "minus_reference_low": interval.low if interval else None,
                "minus_reference_high": interval.high if interval else None,
            }
        )
    return rows


def person_run_rows(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Build one row per model and label list: its person scores at its threshold and its recall at the floor.

    Args:
        groups: The SUK-trained variants under SlavicNER's labels and under SUK's, each run scored at its
            threshold and at the prediction floor.

    Returns:
        The rows, in the order of `person_rows`, then by seed.
    """
    rows = []
    for variant in LABEL_LISTS:
        for run in groups[variant]:
            total = sum(person_counts(run["scores"]).values(), Counts())
            rows.append(
                {
                    "variant": variant,
                    "label_list": LABEL_LISTS[variant],
                    "seed": run["seed"],
                    "run_id": run["run_id"],
                    "source_run_id": run["params"].get("source_run_id"),
                    "picked_threshold": run["threshold"],
                    "person_strict_f1": total.f1,
                    "person_strict_precision": total.precision,
                    "person_strict_recall": total.recall,
                    "person_strict_recall_at_floor": sum(person_counts(run["floor_scores"]).values(), Counts()).recall,
                }
            )
    return rows


# ===============================
# The round's readings
# ===============================


def suk_prompt_readings(
    groups: dict[str, list[dict[str, Any]]], test_gold: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    """Write round 3's tables, and return its clause and audit rows.

    Args:
        groups: Round 2's runs of each variant, each with its picked threshold and test document scores.
        test_gold: The test documents per dataset name.

    Returns:
        `clauses` and `audit` rows for the shared tables `analysis.py` writes.
    """
    # score the re-prompted runs beside the runs they re-predict
    gold = {SLAVICNER: test_gold[SLAVICNER]}
    prompted = prompted_runs(groups, gold)
    both = {variant: groups[variant] for variant in PAIRS.values()} | prompted
    for run in (run for runs in both.values() for run in runs):
        run["floor_scores"] = score_predictions(predictions_dir(run["run_id"], EXPERIMENT.data_dir), gold, "test")
    rows = person_rows(both)
    write_table("train-backbone-suk-prompt-slavicner-person-f1-by-variant", rows)
    write_table("train-backbone-suk-prompt-slavicner-f1-by-label", label_rows(both, gold, [SLAVICNER]))
    write_table("train-backbone-suk-prompt-slavicner-person-f1-by-run", person_run_rows(both))

    # the clause reading: the pilot minus SloBERTa on persons under SUK's labels
    c5 = next(row for row in rows if row["variant"] == PILOT_PROMPT)
    logger.info(
        "C5 pilot person F1 under SUK's labels %.4f; minus SloBERTa %.4f [%.4f, %.4f]",
        c5["person_strict_f1"],
        c5["minus_reference"],
        c5["minus_reference_low"],
        c5["minus_reference_high"],
    )
    clauses = [
        clause_row(
            "C5",
            "persons",
            c5["minus_reference"],
            c5["minus_reference_low"],
            c5["minus_reference_high"],
            None,
            "answered",
        )
    ]

    # the audit counts: the cell, the runs, and each run's validation score against its source's
    persons = sum(1 for e in gold[SLAVICNER] for span in e["spans"] if span["label"] == PERSON)
    runs = [run for group in prompted.values() for run in group]
    matching = sum(math.isclose(run["metrics"][POOLED_METRIC], source_metric(run), abs_tol=SAME_SCORE) for run in runs)
    audit = [
        {
            "check": "round 3: fewest rows per cell",
            "count": len(gold[SLAVICNER]),
            "expected": None,
            "note": f"documents in the SlavicNER test split, holding {persons} gold persons, the cell C5 reads",
        },
        {
            "check": "round 3: tracked runs",
            "count": len(runs),
            "expected": LAUNCHED_RUNS,
            "note": "the SUK-trained models re-predicted with SlavicNER prompted by SUK's labels",
        },
        {
            "check": "round 3: re-predictions matching their round-2 run at 0.5",
            "count": matching,
            "expected": len(runs),
            "note": "logged pooled validation strict span F1, which the prompt change does not touch",
        },
    ]
    return {"clauses": clauses, "audit": audit}
