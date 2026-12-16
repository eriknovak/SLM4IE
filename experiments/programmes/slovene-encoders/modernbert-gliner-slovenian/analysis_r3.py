r"""Read round R3 of modernbert-gliner-slovenian: SlavicNER prompted with SUK's labels.

Round R3 re-predicted the fifteen models round R2 trained with the SUK
training split, with SlavicNER prompted by SUK's five label strings in place
of its own (D9, M7). This script scores each re-predicted model's SlavicNER
test predictions at the threshold round 2 picked for the model it re-predicts,
beside that model's own SlavicNER predictions, and writes:

- each SUK-trained variant's SlavicNER person F1 under each label list, with
  its spread across seeds and the pilot minus SloBERTa with its paired
  interval (C5);
- strict span F1 per label on SlavicNER for the four variants.

Its clause and audit rows go back to `analysis.py`, which writes the shared
tables; run that script, which runs this one:

    MLFLOW_TRACKING_URI=http://localhost:5555 uv run --group analysis --group evaluation \
        python experiments/programmes/slovene-encoders/modernbert-gliner-slovenian/analysis.py
"""

import statistics
from dataclasses import replace
from typing import Any

from analysis import EXPERIMENT, difference, label_rows, logger, write_table
from analysis_helpers import mean_sd, predictions_dir, score_predictions, seeded_runs
from analysis_r2 import PILOT_SUK, REFERENCE_SUK, SLAVICNER

from slm4ie.evaluation.scoring import Counts, DocumentScore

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
LABEL_LISTS = {PILOT_SUK: "SlavicNER's", REFERENCE_SUK: "SlavicNER's", PILOT_PROMPT: "SUK's", REFERENCE_PROMPT: "SUK's"}
# the runs the round's run plan launched: ten pilot and five SloBERTa models
LAUNCHED_RUNS = 15

# ===============================
# Helpers
# ===============================


def person_scores(run: dict[str, Any]) -> dict[str, dict[str, DocumentScore]]:
    """Keep a run's SlavicNER document scores with their strict counts cut to persons, for the paired bootstrap.

    Args:
        run: A scored run.

    Returns:
        SlavicNER's document scores, each with its person counts as its strict counts.
    """
    return {
        SLAVICNER: {
            key: replace(score, strict=score.by_label.get(PERSON, Counts()))
            for key, score in run["scores"][SLAVICNER].items()
        }
    }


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
    """Build one row per variant: SlavicNER person F1 under its label list, and the pilot minus SloBERTa.

    Args:
        groups: The SUK-trained variants under SlavicNER's labels and under SUK's.

    Returns:
        The rows, SUK's label list first, the pilot before SloBERTa.
    """
    persons = {variant: [person_scores(run) for run in runs] for variant, runs in groups.items()}
    rows = []
    for variant in (PILOT_PROMPT, REFERENCE_PROMPT, PILOT_SUK, REFERENCE_SUK):
        counts = [scores[SLAVICNER] for scores in persons[variant]]
        f1, sd = mean_sd([sum((s.strict for s in c.values()), Counts()).f1 for c in counts])
        reference = REFERENCE_PROMPT if variant == PILOT_PROMPT else REFERENCE_SUK if variant == PILOT_SUK else None
        interval = difference(persons[variant], persons[reference], [SLAVICNER]) if reference else None
        rows.append(
            {
                "variant": variant,
                "label_list": LABEL_LISTS[variant],
                "seeds": len(counts),
                "person_strict_f1": f1,
                "person_strict_f1_sd": sd,
                "person_strict_precision": statistics.mean(
                    sum((s.strict for s in c.values()), Counts()).precision for c in counts
                ),
                "person_strict_recall": statistics.mean(
                    sum((s.strict for s in c.values()), Counts()).recall for c in counts
                ),
                "minus_reference": interval.estimate if interval else None,
                "minus_reference_low": interval.low if interval else None,
                "minus_reference_high": interval.high if interval else None,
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
    rows = person_rows(both)
    write_table("repredict-suk-prompt-slavicner-person-f1-by-variant", rows)
    write_table("repredict-suk-prompt-slavicner-f1-by-label", label_rows(both, gold, [SLAVICNER]))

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
        {
            "clause": "C5",
            "qualifier": "persons",
            "value": c5["minus_reference"],
            "ci_low": c5["minus_reference_low"],
            "ci_high": c5["minus_reference_high"],
            "bar": None,
            "margin": None,
            "outcome": "answered",
        }
    ]

    # the audit counts: the cell, the runs, each run paired with its source
    persons = sum(1 for e in gold[SLAVICNER] for span in e["spans"] if span["label"] == PERSON)
    runs = sum(len(group) for group in prompted.values())
    audit = [
        {
            "check": "round 3: fewest rows per cell",
            "count": len(gold[SLAVICNER]),
            "expected": None,
            "note": f"documents in the SlavicNER test split, holding {persons} gold persons, the cell C5 reads",
        },
        {
            "check": "round 3: tracked runs",
            "count": runs,
            "expected": LAUNCHED_RUNS,
            "note": "the SUK-trained models re-predicted with SlavicNER prompted by SUK's labels",
        },
    ]
    return {"clauses": clauses, "audit": audit}
