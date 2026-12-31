"""Test the comparison margin, document weighting and incomplete training logs."""

import csv
import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

from slm4ie.utils.config import load_yaml

_FOLDER = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "programmes"
    / "slovene-encoders"
    / "2026-12-11-modernbert-corpus-length-slovenian"
)


@pytest.mark.parametrize(
    ("name", "labels"),
    [
        ("suk-prompt", ["PER", "LOC", "ORG", "MISC", "DERIV-PER"]),
        ("slavicner-aligned", ["PER", "LOC", "ORG", "EVT", "PRO"]),
        ("suk-swapped", ["PER", "ORG", "LOC", "MISC", "DERIV-PER"]),
        ("slavicner-prompt", ["PER", "ORG", "LOC", "EVT", "PRO"]),
    ],
)
def test_tracked_prompt_command_uses_all_registered_models(
    name: str, labels: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each command selects a distinct prompt on all three tests for the forty saved models."""
    script = _FOLDER / "train_gliner.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--round", "R3", "--tier", "tracked", "repredict", "--set", name])
    args = runpy.run_path(str(script))["get_args"]()
    assert (args.command, args.tier, args.round, args.training_data, args.backbones) == (
        "repredict",
        "tracked",
        "R3",
        "suk",
        None,
    )
    spec = load_yaml(_FOLDER / "configs/train-backbone.yaml")["repredictions"][args.prediction_set]
    with (_FOLDER / spec["source_table"]).open() as source:
        rows = list(csv.DictReader(source))
    assert len({row["run_id"] for row in rows}) == spec["expected_sources"] == 40
    assert spec["splits"] == ["test"]
    assert spec["entries"] == ["ner/slavicner", "ner/ssj500k", "ner/suk"]
    assert spec["prompt_labels"] == {entry: labels for entry in spec["entries"]}


def _load() -> ModuleType:
    """Import the record's analysis script under a name of its own, apart from other records' `analysis`.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location("modernbert_corpus_length_analysis", _FOLDER / "analysis.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("width", "margin"),
    [(3.1, 2.0), (4.0, 2.0), (4.2, 2.5), (1.0, 1.0)],
    ids=["half-rounded-up", "half-on-the-step", "half-just-over-a-step", "floor-of-one-point"],
)
def test_margin_is_half_the_width_rounded_up_to_half_a_point_and_at_least_one(width: float, margin: float) -> None:
    """D6: half the width, rounded up to 0.5 points, never under 1 point."""
    assert _load().margin_from_width(width) == margin


def test_prompt_collapse_requires_two_strict_majorities_and_ignores_misses() -> None:
    """A missing location and a shifted boundary do not count as mislabelling."""
    analysis = _load()
    gold = [dict(start=i, end=i + 1, label=tag) for i, tag in enumerate(["LOC", "LOC", "ORG", "ORG"])]
    wrong = [dict(span, label="PER") for span in gold]
    shifted = [dict(start=1, end=3, label="PER")]
    cells = analysis.prompt_confusion(gold, wrong[:1] + shifted + wrong[2:])
    assert cells["LOC", "unmatched"] == cells["unmatched", "PER"] == 1
    assert not analysis.collapsed(cells)
    assert analysis.collapsed(analysis.prompt_confusion(gold, wrong))


def test_shared_labels_exclude_unseen_predictions_but_count_wrong_exact_labels() -> None:
    """A location called an event is a missed location for F1 and a flip for the diagnostic."""
    analysis = _load()
    gold = [dict(start=i, end=i + 1, label=tag) for i, tag in enumerate(["LOC", "ORG", "PER", "PRO"])]
    predictions = [dict(span, score=0.8) for span in gold]
    predictions[0]["label"] = "EVT"
    predictions[2]["score"] = 0.5
    cells, scores, documents = analysis.prompt_scores([{"id": "a", "spans": gold}], {"a": predictions}, 0.5)
    assert scores["shared"].f1 == 0.5
    assert cells["LOC", "EVT"] == cells["PER", "unmatched"] == 1
    assert analysis.prompt_rates(documents.sum(axis=0)) == pytest.approx([50, 100 / 3, 100, 0])


def test_label_error_requires_exact_boundaries_and_score_over_threshold() -> None:
    """A span at threshold and a partial overlap cannot count as a swapped label."""
    gold = [{"start": 0, "end": 5, "label": "LOC"}]
    wrong = {"start": 0, "end": 5, "label": "ORG", "score": 0.8}
    classify = _load().label_errors
    assert classify(gold, [wrong], 0.8)["LOC", "unmatched"] == 1
    assert classify(gold, [{**wrong, "end": 4}], 0.5)["LOC", "unmatched"] == 1
    assert classify(gold, [wrong], 0.5)["LOC", "ORG"] == 1


def test_prompt_contrasts_resamples_seeds_independently_across_checkpoints() -> None:
    """Identical seed-level spread cancels within a checkpoint but stays uncertain across checkpoints."""
    import numpy as np

    analysis = _load()
    # five high seeds and five low seeds with identical per-document counts
    high = np.array([[2, 2, 2, 0, 1, 0, 1]], dtype=float)
    low = np.array([[1, 2, 2, 1, 1, 1, 1]], dtype=float)
    seeds = [high] * 5 + [low] * 5
    groups = {
        (rule, variant, prompt): seeds
        for rule in ("validation", "fixed", "floor")
        for variant in analysis.R2_VARIANTS
        for prompt in analysis.PROMPTS
    }
    rows = analysis.prompt_contrasts("slavicner", groups)
    within = next(
        r
        for r in rows
        if r["threshold_rule"] == "validation" and r["comparison"] == "prompt" and r["metric"] == "shared_f1"
    )
    across = next(
        r
        for r in rows
        if r["threshold_rule"] == "validation" and r["comparison"] == "checkpoint" and r["metric"] == "shared_f1"
    )
    assert (within["ci_low"], within["ci_high"]) == (0.0, 0.0)
    assert across["ci_low"] < 0.0 < across["ci_high"]


def test_prompt_rates_returns_zero_on_empty_denominators() -> None:
    """Zero-mention subsets must yield 0.0 instead of NaN."""
    import numpy as np

    analysis = _load()
    assert analysis.prompt_rates(np.zeros((1, 7), dtype=float)).tolist() == [[0.0, 0.0, 0.0, 0.0]]


def test_seed_pairing_cancels_identical_runs() -> None:
    """Matching the seed draws must cancel differences across identical sets of runs."""
    from slm4ie.evaluation.scoring import Counts

    runs = [{"a": Counts(1, 1, 1)}, {"a": Counts(0, 0, 1)}]
    assert _load().matched_seed_interval(runs, runs) == (0, 0)


def test_pilot_control_uses_disjoint_seed_halves() -> None:
    """The control subtracts early seeds from late seeds on the same documents."""
    analysis = _load()
    groups = {"pilot-suk": list(range(1, 11))}
    assert analysis.comparison_runs(groups, "C8", "pilot-suk", "pilot-suk") == ([6, 7, 8, 9, 10], [1, 2, 3, 4, 5])


def test_paired_loss_requires_matching_documents() -> None:
    """A missing comparison document cannot contribute a zero loss."""
    row = {"document": "a", "masked_tokens": "1", "loss_sum": "2"}
    with pytest.raises(ValueError, match="document sets"):
        _load().paired_loss_difference([row], [row, {**row, "document": "b"}])


def test_document_interval_resamples_all_chunks_together() -> None:
    """A two-chunk document contributes one draw with both chunks' masked tokens."""
    rows = [
        {"document": "a", "masked_tokens": "1", "loss_sum": "0"},
        {"document": "a", "masked_tokens": "3", "loss_sum": "4"},
        {"document": "b", "masked_tokens": "1", "loss_sum": "2"},
    ]
    assert _load().document_loss(rows) == {"documents": 2, "loss": 1.2, "ci_low": 1, "ci_high": 2}


def test_missing_batches_cannot_count_as_stable() -> None:
    """A gap invalidates its window without hiding the next window's spike."""
    tokens = {i: i * 1000 for i in range(1001)}
    loss = {i: 1.0 for i in range(1000) if i != 30}
    norms = {i: 0.1 for i in range(10, 1001, 10) if i != 30}
    norms[510] = 1.0
    gap, complete = _load().training_bins("six-pass", "test", tokens, loss, norms)
    assert (gap["loss_spike"], gap["norm_spike"]) == (None, None)
    assert (complete["loss_spike"], complete["norm_spike"]) == (0, 1)


def test_overlap_hashes_drop_punctuation_tokens_and_match_naive_roll() -> None:
    """Punctuation-stripped hashing matches naive rolling hashes for 16-token windows."""
    import numpy as np

    spec = importlib.util.spec_from_file_location(
        "modernbert_corpus_length_overlap", _FOLDER / "count_split_overlap.py"
    )
    assert spec is not None and spec.loader is not None
    overlap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(overlap)

    ids = np.arange(1, 25, dtype=np.int64)
    keep = np.ones(30, dtype=np.bool_)
    keep[5] = False
    filtered = overlap.keep_alphanumeric(ids, keep)
    assert 5 not in filtered.tolist()

    fast = overlap.window_hashes(filtered)
    slow = np.zeros(len(filtered) - overlap.WINDOW + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for offset in range(overlap.WINDOW):
            slow = slow * overlap.HASH_BASE + filtered[offset : offset + len(slow)].astype(np.uint64)
    assert np.array_equal(fast, slow)
