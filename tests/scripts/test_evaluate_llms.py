"""Tests for scripts/evaluate_llms.py argument parsing."""

import pytest

import scripts.evaluate_llms as evaluate


# ===============================
# Test Data
# ===============================

REQUIRED = ["run", "--backend", "vllm", "--model", "m", "--entry", "ner/suk", "--split", "val", "--answers-dir", "a"]

# ===============================
# run
# ===============================


def test_run_defaults_to_unseen_examples_and_every_window():
    """A run names no example variant or budget unless asked."""
    args = evaluate.parse_args(REQUIRED)

    assert args.examples == "unseen"
    assert args.window_budget is None


def test_resume_and_force_are_exclusive():
    """A run cannot both continue and discard its answers file."""
    with pytest.raises(SystemExit):
        evaluate.parse_args([*REQUIRED, "--resume", "--force"])


def test_option_values_are_read_as_yaml():
    """Backend options keep their YAML types, so false is a bool, 7 an int and a URL a string."""
    pairs = ["enable_thinking=false", "seed=7", "url=http://host:1"]
    args = evaluate.parse_args([*REQUIRED, *(arg for pair in pairs for arg in ("--option", pair))])

    assert evaluate._parse_options(args.option) == {"enable_thinking": False, "seed": 7, "url": "http://host:1"}


def test_a_pair_without_equals_sign_is_rejected():
    """An option that is not KEY=VALUE stops the script."""
    with pytest.raises(SystemExit):
        evaluate._parse_options(["seed"])


def test_model_and_model_key_are_exclusive():
    """A run names its model either directly or by key, never both."""
    with pytest.raises(SystemExit):
        evaluate.parse_args([*REQUIRED, "--model-key", "gams-9b"])


# ===============================
# memory
# ===============================


def test_memory_takes_several_model_keys():
    """One memory call reads several models, in the order named."""
    args = evaluate.parse_args(["memory", "--model-key", "gams-9b", "--model-key", "gemma4-12b"])

    assert args.model_key == ["gams-9b", "gemma4-12b"]


def test_memory_needs_a_model_key():
    """A memory call without a model reads nothing and stops."""
    with pytest.raises(SystemExit):
        evaluate.parse_args(["memory"])


def test_a_tracked_call_without_a_tracking_server_stops(monkeypatch):
    """--experiment without MLFLOW_TRACKING_URI exits with an error before any model loads."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    assert evaluate.main(["memory", "--model-key", "gams-9b", "--experiment", "e"]) == evaluate.ERROR_EXIT_CODE


def test_a_tag_without_equals_sign_stops_before_any_model_loads():
    """A `--tag` that is not KEY=VALUE exits with an error."""
    assert evaluate.main(["memory", "--model-key", "gams-9b", "--tag", "tier"]) == evaluate.ERROR_EXIT_CODE


def test_tag_values_stay_text(monkeypatch):
    """A tag value YAML would read as an octal number, such as a short commit hash, reaches MLflow as written."""
    seen = {}
    monkeypatch.setattr(evaluate, "measure_vllm_memory", lambda key, config, experiment, tags: seen.update(tags))

    assert evaluate.main(["memory", "--model-key", "gams-9b", "--tag", "base_commit=0123456"]) == 0
    assert seen == {"base_commit": "0123456"}


def test_default_model_list_is_the_benchmark_records(monkeypatch):
    """Without `--models-config`, a model key is read from the benchmark record's committed model list."""
    seen = []
    monkeypatch.setattr(evaluate, "measure_vllm_memory", lambda key, config, experiment, tags: seen.append(config))

    assert evaluate.main(["memory", "--model-key", "gams-9b"]) == 0
    assert seen[0].is_file()
