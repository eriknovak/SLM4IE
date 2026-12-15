"""Tests for slm4ie.evaluation.gliner_training."""

import hashlib
from pathlib import Path

import pytest

from slm4ie.evaluation.gliner_training import (
    GlinerExperiment,
    backbone_settings,
    prepare_backbone,
    repredict,
    run,
    spans_above,
)

pytestmark = pytest.mark.dependency_groups("evaluation")

# ===============================
# Test Data
# ===============================

WEIGHTS = b"pretend weights"
FIXED = {"lr_encoder": 2.0e-5, "lr_others": 1.0e-4, "warmup_ratio": 0.1, "weight_decay": 0.05}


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


def test_spans_above_keeps_only_spans_scored_over_the_threshold() -> None:
    """A span scored at the threshold or under it is dropped, as GLiNER drops it."""
    spans = [
        [{"start": 0, "end": 5, "label": "PER", "score": 0.9}, {"start": 6, "end": 9, "label": "LOC", "score": 0.5}],
        [{"start": 0, "end": 4, "label": "ORG", "score": 0.2}],
    ]

    assert spans_above(spans, 0.5) == [[spans[0][0]], []]


def test_repredict_logs_its_runs_to_the_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A re-prediction run is logged to the experiment's own MLflow experiment, not the default one."""
    import gliner
    import mlflow

    # a local store holding one finished round-1 run whose model cannot load
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = GlinerExperiment(slug="pilot-gliner", folder=tmp_path, repo_root=tmp_path, round="R2")
    stored = mlflow.MlflowClient().create_experiment(experiment.mlflow_experiment, artifact_location=str(tmp_path))
    source = mlflow.MlflowClient().create_run(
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
    mlflow.MlflowClient().log_param(source.info.run_id, "training_data", "pile-ner")
    mlflow.MlflowClient().set_tag(source.info.run_id, "model_dir", str(tmp_path / "model"))
    mlflow.MlflowClient().set_terminated(source.info.run_id)

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no model in a test")

    monkeypatch.setattr(gliner.GLiNER, "from_pretrained", refuse)
    config = {"window_chars": 1000, "evaluation": {"threshold": 0.5}, "pile_ner": {"revision": "r"}}

    with pytest.raises(RuntimeError, match="no model"):
        repredict(experiment, config, tmp_path / "config.yaml", ["pilot"], "R1", "scratch", (0, 1))

    runs = mlflow.MlflowClient().search_runs(
        [stored], filter_string="attributes.run_name = 'repredict-train-pilot-seed0'"
    )
    assert len(runs) == 1
