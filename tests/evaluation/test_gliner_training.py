"""Tests for slm4ie.evaluation.gliner_training."""

import hashlib
from pathlib import Path
from typing import Any

import pytest

from slm4ie.evaluation.gliner_training import (
    GlinerExperiment,
    backbone_settings,
    entry_label_strings,
    predict_entries,
    predict_entry,
    prepare_backbone,
    repredict,
    run,
    spans_above,
    training_records,
)

pytestmark = pytest.mark.dependency_groups("evaluation")

# ===============================
# Test Data
# ===============================

WEIGHTS = b"pretend weights"
REPREDICTIONS = {
    "val-threshold": {"source_round": "R1", "training_data": "pile-ner"},
    "suk-prompt": {
        "source_round": "R2",
        "training_data": "pile-ner+suk",
        "prompt_labels": {"ner/slavicner": "ner/suk"},
    },
}
REPREDICT_CONFIG = {
    "window_chars": 1000,
    "evaluation": {"threshold": 0.5},
    "pile_ner": {"revision": "r"},
    "repredictions": REPREDICTIONS,
}
FIXED = {"lr_encoder": 2.0e-5, "lr_others": 1.0e-4, "warmup_ratio": 0.1, "weight_decay": 0.05}


class Loaded:
    """A stand-in model that moves to a device and to eval mode."""

    def to(self, device: str) -> "Loaded":
        """Stay put, as no device is used."""
        return self

    def eval(self) -> "Loaded":
        """Stay as it is, as nothing trains."""
        return self


def local_config(sha256: str) -> dict:
    """Build a config whose one backbone is a local checkpoint folder.

    Args:
        sha256: The hash the config pins for the weights.

    Returns:
        The config.
    """
    return {"backbones": {"pilot": {"model": "a local pilot", "local": "raw/pilot", "sha256": sha256}}}


# ===============================
# Tests
# ===============================


def test_from_script_names_the_experiment_after_its_folder(tmp_path: Path) -> None:
    """The slug, MLflow experiment, config and data folder follow the script's folder."""
    script = tmp_path / "experiments" / "programmes" / "encoders" / "pilot-gliner" / "train_gliner.py"

    experiment = GlinerExperiment.from_script(script, round="R2")

    assert experiment.slug == "pilot-gliner"
    assert experiment.mlflow_experiment == "slm4ie/pilot-gliner"
    assert experiment.config_path == script.parent / "configs" / "train-backbone.yaml"
    assert experiment.data_dir == tmp_path / "data" / "experiments" / "pilot-gliner"


def test_from_script_leaves_the_opening_date_out_of_the_slug(tmp_path: Path) -> None:
    """A folder named `<date opened>-<slug>` keeps its config path and gives the bare slug."""
    script = tmp_path / "experiments" / "programmes" / "encoders" / "2026-12-11-pilot-gliner" / "train_gliner.py"

    experiment = GlinerExperiment.from_script(script)

    assert experiment.slug == "pilot-gliner"
    assert experiment.config_path == script.parent / "configs" / "train-backbone.yaml"


def test_prepare_backbone_returns_the_local_checkpoint_folder(tmp_path: Path) -> None:
    """A local backbone whose weights match the pinned hash is used in place."""
    folder = tmp_path / "raw" / "pilot"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(WEIGHTS)

    model_name = prepare_backbone(local_config(hashlib.sha256(WEIGHTS).hexdigest()), "pilot", tmp_path)

    assert model_name == str(folder)


def test_prepare_backbone_refuses_weights_whose_hash_differs(tmp_path: Path) -> None:
    """A local backbone whose weights differ from the pinned hash is refused."""
    folder = tmp_path / "raw" / "pilot"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(WEIGHTS)

    with pytest.raises(ValueError, match="sha256"):
        prepare_backbone(local_config("0" * 64), "pilot", tmp_path)


def test_backbone_settings_takes_fixed_settings_without_a_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backbone with fixed settings trains at them without opening a study."""
    monkeypatch.delenv("OPTUNA_STORAGE", raising=False)
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path)
    config = {"backbones": {"sloberta": {"model": "EMBEDDIA/sloberta", "settings": FIXED}}}

    params, source = backbone_settings(experiment, config, "sloberta", "tracked")

    assert (params, source) == (FIXED, "config")


def test_search_refuses_a_backbone_with_fixed_settings(tmp_path: Path) -> None:
    """A study is never opened for a backbone the config pins to fixed settings."""
    config_path = tmp_path / "train-backbone.yaml"
    config_path.write_text(
        "backbones:\n  sloberta: {model: EMBEDDIA/sloberta, settings: {lr_encoder: 2.0e-5}}\n"
        "schedule: {steps: 10, eval_every: 5}\nsmoke: {backbones: []}\n",
        encoding="utf-8",
    )
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path)

    with pytest.raises(ValueError, match="fixed settings"):
        run(experiment, "search", config_path=config_path, data_dir=tmp_path, backbones=["sloberta"])


def test_train_refuses_a_local_backbone_that_pins_no_hash(tmp_path: Path) -> None:
    """A local checkpoint not yet exported pins no sha256, so `train` refuses it before any run."""
    config_path = tmp_path / "train-backbone.yaml"
    config_path.write_text(
        "backbones:\n  six-pass: {model: a later export, local: final/six-pass, settings: {lr_encoder: 2.0e-5}}\n"
        "schedule: {steps: 10, eval_every: 5}\nsmoke: {backbones: []}\n",
        encoding="utf-8",
    )
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path)

    with pytest.raises(KeyError, match="pin no sha256"):
        run(experiment, "train", config_path=config_path, data_dir=tmp_path, backbones=["six-pass"])


def test_sweep_selects_lowest_best_threshold_across_validation_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The true span falls below 0.5. A false span at 0.15 must be excluded."""
    from types import SimpleNamespace

    from slm4ie.evaluation.gliner_training import sweep_score

    gold = {"start": 0, "end": 3, "label": "PER"}
    validation = [("a", [{"id": "1", "spans": [gold]}]), ("b", [{"id": "2", "spans": []}])]

    def predict(model, config, entry, examples, threshold):
        assert threshold == 0.05
        return SimpleNamespace(spans=[[{**gold, "score": 0.35 if entry == "a" else 0.15}]])

    monkeypatch.setattr("slm4ie.evaluation.gliner_training.predict_entry", predict)
    assert sweep_score(None, {"prediction_floor": 0.05}, validation) == (0.15, 1.0)


def test_suk_requires_its_own_pilot_smoke(tmp_path: Path) -> None:
    """An English pilot pass cannot qualify another checkpoint for Slovene training."""
    experiment = GlinerExperiment.from_script(
        Path(__file__).resolve().parents[2]
        / "experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/train_gliner.py",
        round="R2",
    )
    smoke = tmp_path / "interim/smoke"
    smoke.mkdir(parents=True)
    (smoke / "pilot.json").write_text('{"passed": true}')
    with pytest.raises(ValueError, match="pilot-suk.json"):
        run(experiment, "train", data_dir=tmp_path, backbones=["six-pass"], training_data="suk", seed_set="r2")


def test_suk_rejects_unregistered_calibration_backbone(tmp_path: Path) -> None:
    """Slovene-only training rejects the R1 calibration checkpoint even after pilot-suk smoke passes."""
    experiment = GlinerExperiment.from_script(
        Path(__file__).resolve().parents[2]
        / "experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/train_gliner.py",
        round="R2",
    )
    smoke = tmp_path / "interim/smoke"
    smoke.mkdir(parents=True)
    (smoke / "pilot-suk.json").write_text('{"passed": true}')
    with pytest.raises(KeyError, match="pilot-half"):
        run(experiment, "train", data_dir=tmp_path, backbones=["pilot-half"], training_data="suk", seed_set="r2")


def test_tracked_suk_uses_ten_seeds_and_pinned_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the registered schedule with stand-ins for the GPU, data and tracking server."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from slm4ie.evaluation import gliner_training as training

    # supply a pilot pass and a deterministic input file
    experiment = GlinerExperiment.from_script(
        Path(__file__).resolve().parents[2]
        / "experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/train_gliner.py",
        round="R2",
    )
    smoke = tmp_path / "interim/smoke"
    smoke.mkdir(parents=True)
    (smoke / "pilot-suk.json").write_text('{"passed": true}')
    entry = training.task_entry("ner/suk")
    (tmp_path / entry.splits["train"]).write_bytes(WEIGHTS)
    monkeypatch.setattr(training, "resolve_output_dir", lambda *_: tmp_path)
    monkeypatch.setattr(training, "training_records", lambda *_: [])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5555")
    monkeypatch.setattr(training, "finished_run_names", lambda *_: set())
    runs = MagicMock(side_effect=lambda *a, **kw: nullcontext())
    inputs = MagicMock()
    monkeypatch.setattr(training, "mlflow_run", runs)
    monkeypatch.setattr(training, "log_run_inputs", inputs)
    for name in (
        "ensure_experiment",
        "build_model",
        "train_model",
        "predict_entries",
        "log_metrics",
        "log_artifacts",
        "set_tags",
        "free_gpu",
    ):
        monkeypatch.setattr(training, name, MagicMock())

    # check every seed and the dataset identity saved for each run
    assert run(experiment, "train", data_dir=tmp_path, tier="tracked", training_data="suk", seed_set="r2") == 0
    assert runs.call_count == inputs.call_count == 40
    expected = {
        (key + "-suk", str(seed)) for key in ("pilot", "pilot-length", "four-pass", "six-pass") for seed in range(1, 11)
    }
    tags = [call.kwargs["tags"] for call in runs.call_args_list]
    assert {(tag["variant"], tag["seed"]) for tag in tags} == expected
    assert all(tag["round"] == "R2" and tag["tier"] == "tracked" for tag in tags)
    for call in inputs.call_args_list:
        assert call.args[2]["steps"] == 2500
        assert call.args[3]["lr_encoder"] == 4e-5
        assert call.args[2]["suk_train_sha256"] == hashlib.sha256(WEIGHTS).hexdigest()


def test_suk_only_training_reads_only_slovene_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SUK-only path needs no English dataset or revision."""

    def split(entry: str, part: str) -> list[dict[str, Any]]:
        assert (entry, part) == ("ner/suk", "train")
        return [{"id": "1", "text": "Ana.", "spans": [{"start": 0, "end": 3, "label": "PER"}]}]

    monkeypatch.setattr("slm4ie.evaluation.gliner_training.load_split", split)
    labels = dict(PER="oseba", LOC="lokacija", ORG="organizacija", MISC="ostalo")
    labels["DERIV-PER"] = "svojilni pridevnik iz imena"
    records = training_records({"label_strings": labels, "window_chars": 1000}, tmp_path, "suk")
    assert [record["ner"] for record in records] == [[(0, 0, "oseba")]]


def test_spans_above_keeps_only_spans_scored_over_the_threshold() -> None:
    """A span scored at the threshold or under it is dropped, as GLiNER drops it."""
    spans = [
        [{"start": 0, "end": 5, "label": "PER", "score": 0.9}, {"start": 6, "end": 9, "label": "LOC", "score": 0.5}],
        [{"start": 0, "end": 4, "label": "ORG", "score": 0.2}],
    ]

    assert spans_above(spans, 0.5) == [[spans[0][0]], []]


def finished_source_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> tuple[Any, str, GlinerExperiment]:
    """Store one finished round-1 seeded run in a local MLflow store, tagged with a saved model folder.

    Args:
        tmp_path: The test's folder, which holds the store.
        monkeypatch: Points the tracking URI at the store.
        model_dir: The folder the run's `model_dir` tag names.

    Returns:
        A client of the store, the MLflow experiment id and the experiment.
    """
    import mlflow

    # a local store in the test's folder, so nothing lands in the repository
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    client = mlflow.MlflowClient(uri)
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path, round="R2")
    stored = client.create_experiment(experiment.mlflow_experiment, artifact_location=str(tmp_path))
    source = client.create_run(
        stored,
        run_name="train-pilot-seed0",
        tags={
            "tier": "scratch",
            "round": "R1",
            "type": "baseline",
            "backbone": "pilot",
            "variant": "pilot",
            "seed": "0",
        },
    )
    client.log_param(source.info.run_id, "training_data", "pile-ner")
    client.set_tag(source.info.run_id, "model_dir", str(model_dir))
    client.set_terminated(source.info.run_id)
    return client, stored, experiment


def test_slovene_scratch_reuses_tracked_seed_one_and_checks_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scratch prediction uses the tracked model with Slovene prompts and test splits only."""
    import gliner
    import torch

    from slm4ie.evaluation import gliner_training

    client, stored, original = finished_source_run(tmp_path, monkeypatch, tmp_path / "model")
    experiment = GlinerExperiment(original.slug, tmp_path, tmp_path, "R3")
    name = "train-pilot-suk-seed1"
    tags = dict(tier="tracked", round="R2", type="baseline", backbone="pilot", variant="pilot-suk", seed="1")
    source = client.create_run(stored, run_name=name, tags=tags)
    client.log_param(source.info.run_id, "training_data", "suk")
    client.set_terminated(source.info.run_id)
    (tmp_path / "final" / "models" / f"{name}-tracked").mkdir(parents=True)
    spec = dict(
        source_round="R2",
        training_data="suk",
        source_tier="tracked",
        scratch_seed=1,
        entries=["ner/suk"],
        splits=["test"],
        prompt_labels={"ner/suk": ["PER"]},
        expected_sources=1,
    )
    config = {
        **REPREDICT_CONFIG,
        "repredictions": {"ordered": spec},
        "suk": {"label_strings": {"PER": "oseba"}},
        "evaluation": {"threshold": 0.5, "batch_size": 1},
    }
    args = (experiment, config, tmp_path / "config.yaml", tmp_path, ["pilot"], "ordered")
    with pytest.raises(ValueError, match="expected 1"):
        repredict(experiment, config, tmp_path / "config.yaml", tmp_path, ["four-pass"], "ordered", "tracked", (0, 1))

    class Model(Loaded):
        config = type("Config", (), {"max_len": 0})

        def inference(self, texts, labels, **kwargs):
            assert labels == ["oseba"]
            return [[]]

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", lambda path: Model())
    monkeypatch.setattr(gliner_training, "load_split", lambda entry, split: [{"id": "1", "text": "Ana"}])
    repredict(*args, "scratch", (0, 1))
    (result,) = client.search_runs([stored], filter_string="tags.round = 'R3'")
    assert result.data.tags["source_run_id"] == source.info.run_id
    assert result.data.tags["tier"] == "scratch"
    assert "test_suk_windows" in result.data.metrics
    assert "val_suk_windows" not in result.data.metrics


def test_repredict_logs_its_runs_to_the_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A re-prediction run is logged to the experiment's own MLflow experiment, not the default one."""
    import gliner

    client, stored, experiment = finished_source_run(tmp_path, monkeypatch, tmp_path / "model")
    (tmp_path / "final" / "models" / "train-pilot-seed0-scratch").mkdir(parents=True)

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no model in a test")

    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", refuse)

    with pytest.raises(RuntimeError, match="no model"):
        repredict(
            experiment,
            REPREDICT_CONFIG,
            tmp_path / "config.yaml",
            tmp_path,
            ["pilot"],
            "val-threshold",
            "scratch",
            (0, 1),
        )

    runs = client.search_runs(
        [stored], filter_string="attributes.run_name = 'repredict-val-threshold-train-pilot-seed0'"
    )
    assert len(runs) == 1


def test_repredict_loads_the_model_train_saved_in_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model loads from the data folder by run name, though the run's tag names a removed snapshot."""
    import gliner

    finished_source_run(tmp_path, monkeypatch, tmp_path / "removed-snapshot" / "model")
    saved = tmp_path / "final" / "models" / "train-pilot-seed0-scratch"
    saved.mkdir(parents=True)
    loaded = []

    def record(path: str) -> None:
        loaded.append(path)
        raise RuntimeError("no model in a test")

    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", record)
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path, round="R2")

    with pytest.raises(RuntimeError, match="no model"):
        repredict(
            experiment,
            REPREDICT_CONFIG,
            tmp_path / "config.yaml",
            tmp_path,
            ["pilot"],
            "val-threshold",
            "scratch",
            (0, 1),
        )

    assert loaded == [str(saved)]


def test_repredict_selects_only_the_source_rounds_pile_ner_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of another round or trained with the SUK split is not re-predicted, and the new run's variant follows."""
    import gliner

    from slm4ie.evaluation import gliner_training

    # one eligible round-1 run, and a round-2 run trained with the SUK split
    client, stored, experiment = finished_source_run(tmp_path, monkeypatch, tmp_path / "model")
    other = client.create_run(
        stored,
        run_name="train-pilot-suk-seed0",
        tags={
            "tier": "scratch",
            "round": "R2",
            "type": "baseline",
            "backbone": "pilot",
            "variant": "pilot-suk",
            "seed": "0",
        },
    )
    client.log_param(other.info.run_id, "training_data", "pile-ner+suk")
    client.set_terminated(other.info.run_id)
    for name in ("train-pilot-seed0-scratch", "train-pilot-suk-seed0-scratch"):
        (tmp_path / "final" / "models" / name).mkdir(parents=True)

    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", lambda path: Loaded())
    monkeypatch.setattr(gliner_training, "predict_entries", lambda model, config, out_dir: {})

    repredict(
        experiment, REPREDICT_CONFIG, tmp_path / "config.yaml", tmp_path, ["pilot"], "val-threshold", "scratch", (0, 1)
    )

    runs = client.search_runs([stored], filter_string="attributes.run_name LIKE 'repredict-%'")
    assert [(run.info.run_name, run.data.tags["variant"]) for run in runs] == [
        ("repredict-val-threshold-train-pilot-seed0", "pilot-val-threshold")
    ]


def test_repredict_takes_the_round_and_training_data_its_set_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The suk-prompt set re-predicts the round-2 run trained with SUK, prompts SlavicNER with SUK's labels."""
    import gliner

    from slm4ie.evaluation import gliner_training

    # a round-1 run and a round-2 run trained with the SUK split
    client, stored, experiment = finished_source_run(tmp_path, monkeypatch, tmp_path / "model")
    other = client.create_run(
        stored,
        run_name="train-pilot-suk-seed0",
        tags={
            "tier": "scratch",
            "round": "R2",
            "type": "baseline",
            "backbone": "pilot",
            "variant": "pilot-suk",
            "seed": "0",
        },
    )
    client.log_param(other.info.run_id, "training_data", "pile-ner+suk")
    client.set_terminated(other.info.run_id)
    for name in ("train-pilot-seed0-scratch", "train-pilot-suk-seed0-scratch"):
        (tmp_path / "final" / "models" / name).mkdir(parents=True)

    prompts = []
    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", lambda path: Loaded())
    monkeypatch.setattr(
        gliner_training, "predict_entries", lambda model, config, out_dir: prompts.append(config["prompt_labels"]) or {}
    )

    repredict(
        experiment, REPREDICT_CONFIG, tmp_path / "config.yaml", tmp_path, ["pilot"], "suk-prompt", "scratch", (0, 1)
    )

    runs = client.search_runs([stored], filter_string="attributes.run_name LIKE 'repredict-%'")
    assert [(run.info.run_name, run.data.tags["variant"]) for run in runs] == [
        ("repredict-suk-prompt-train-pilot-suk-seed0", "pilot-suk-suk-prompt")
    ]
    assert prompts == [{"ner/slavicner": "ner/suk"}]


def test_test_only_predictions_write_only_requested_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test inference produces no validation scores or unrequested artifacts."""
    import torch
    from types import SimpleNamespace

    from slm4ie.evaluation import gliner_training

    model = SimpleNamespace(inference=lambda *args, **kwargs: [[]], config=SimpleNamespace(max_len=0))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(gliner_training, "load_split", lambda entry, split: [{"id": "1", "text": "Ana"}])
    config = {
        "evaluation": {"entries": ["ner/suk", "ner/slavicner"], "batch_size": 1, "threshold": 0.5},
        "label_strings": {"PER": "oseba"},
        "prompt_labels": {"ner/slavicner": ["PER"]},
        "window_chars": 1000,
    }
    metrics = predict_entries(model, config, tmp_path, entries=["ner/slavicner"], splits=["test"])
    assert [file.name for file in tmp_path.iterdir()] == ["test-slavicner.jsonl.gz"]
    assert not any(key.startswith("val_") for key in metrics)


def test_ordered_prompt_tags_preserve_positions_and_reject_unknown_labels() -> None:
    """A swapped prompt keeps the supplied order even when the dictionary differs."""
    config = {"label_strings": {"LOC": "lokacija", "ORG": "organizacija"}}
    assert list(entry_label_strings(config, ["ORG", "LOC"]).values()) == ["organizacija", "lokacija"]
    with pytest.raises(KeyError, match="EVT"):
        entry_label_strings(config, ["ORG", "EVT"])


def test_predict_entry_prompts_an_entry_with_the_labels_of_the_entry_it_is_mapped_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SlavicNER mapped to SUK is prompted with SUK's five label strings, in SUK's order."""
    from slm4ie.evaluation import gliner_training

    prompted = []
    monkeypatch.setattr(
        gliner_training, "predict_documents", lambda model, examples, labels, **kwargs: prompted.append(labels)
    )
    tags = ["PER", "LOC", "ORG", "MISC", "DERIV-PER", "EVT", "PRO"]
    config = {
        "label_strings": {tag: tag.lower() for tag in tags},
        "evaluation": {"batch_size": 1},
        "window_chars": 1000,
        "prompt_labels": {"ner/slavicner": "ner/suk"},
    }

    predict_entry(None, config, "ner/slavicner", [], 0.05)

    assert list(prompted[0]) == ["PER", "LOC", "ORG", "MISC", "DERIV-PER"]


def test_repredict_skips_a_source_already_re_predicted_into_the_sets_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished re-prediction of the source into the set's variant, whatever its run name, is not redone."""
    import gliner

    from slm4ie.evaluation import gliner_training

    # a re-prediction logged under another run name
    client, stored, experiment = finished_source_run(tmp_path, monkeypatch, tmp_path / "model")
    source = client.search_runs([stored], filter_string="attributes.run_name = 'train-pilot-seed0'")[0]
    earlier = client.create_run(
        stored,
        run_name="repredict-train-pilot-seed0",
        tags={"tier": "scratch", "variant": "pilot-val-threshold", "source_run_id": source.info.run_id},
    )
    client.set_terminated(earlier.info.run_id)
    (tmp_path / "final" / "models" / "train-pilot-seed0-scratch").mkdir(parents=True)
    loaded = []
    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", lambda path: loaded.append(path) or Loaded())
    monkeypatch.setattr(gliner_training, "predict_entries", lambda model, config, out_dir: {})

    repredict(
        experiment, REPREDICT_CONFIG, tmp_path / "config.yaml", tmp_path, ["pilot"], "val-threshold", "scratch", (0, 1)
    )

    assert loaded == []


def test_run_refuses_a_re_prediction_set_the_config_does_not_name(tmp_path: Path) -> None:
    """An unknown set fails before any worker starts or any model loads."""
    import yaml

    config_path = tmp_path / "config.yaml"
    with config_path.open("w") as stream:
        yaml.safe_dump({"backbones": {"pilot": {"model": "m"}}, "repredictions": REPREDICTIONS}, stream)
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path, round="R3")

    with pytest.raises(ValueError, match="suk-promt"):
        run(experiment, "repredict", config_path=config_path, data_dir=tmp_path, prediction_set="suk-promt")
