"""The lexicons registry `configs/data/lexicons.yaml` loaded into `LexiconsConfig`."""

from dataclasses import dataclass, field
from pathlib import Path

from slm4ie.utils.config import load_yaml
from slm4ie.utils.io import resolve_project_path
from slm4ie.utils.parallel import WorkerSettings, parse_worker_settings


@dataclass
class LexiconsConfig:
    """Resolved contents of `configs/data/lexicons.yaml`.

    Attributes:
        input_dir: Root holding the per-dataset raw download directories.
        output_dir: Directory the `<key>.jsonl.gz` outputs are written to.
        datasets: Dataset keys declared for conversion.
        workers: Memory per worker of the conversion pool.
    """

    input_dir: Path
    output_dir: Path
    datasets: list[str] = field(default_factory=list)
    workers: WorkerSettings = field(default_factory=WorkerSettings)


def load_lexicons_config(config_path: Path) -> LexiconsConfig:
    """Load and validate the lexicons YAML config.

    Args:
        config_path: Path to `configs/data/lexicons.yaml`.

    Returns:
        The parsed config with project-relative directories resolved.

    Raises:
        FileNotFoundError: If `config_path` does not exist.
        ValueError: If required fields are missing or malformed.
    """
    # read the raw fields
    raw = load_yaml(config_path)
    input_dir = raw.get("input_dir")
    output_dir = raw.get("output_dir")
    datasets = raw.get("datasets") or []

    # validate the fields
    missing: list[str] = []
    if not input_dir:
        missing.append("input_dir")
    if not output_dir:
        missing.append("output_dir")
    if missing:
        raise ValueError(f"Lexicons config {config_path} is missing required fields: {', '.join(missing)}")
    if not isinstance(input_dir, str) or not isinstance(output_dir, str):
        raise ValueError(f"Lexicons config {config_path}: `input_dir` and `output_dir` must be strings.")
    if not isinstance(datasets, list) or not all(isinstance(k, str) for k in datasets):
        raise ValueError(f"Lexicons config {config_path}: `datasets` must be a list of strings.")

    # resolve the directories
    return LexiconsConfig(
        input_dir=resolve_project_path(input_dir),
        output_dir=resolve_project_path(output_dir),
        datasets=list(datasets),
        workers=parse_worker_settings(raw.get("workers"), f"Lexicons config {config_path}"),
    )
