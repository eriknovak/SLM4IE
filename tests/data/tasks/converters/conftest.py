"""Fixtures shared by the converter tests that read a raw source in its own format."""

import gzip
import json
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from slm4ie.data.tasks.run import convert_tasks

FIXTURES = Path(__file__).parent / "fixtures"
ALL_SPLITS = {"train": "train.jsonl.gz", "val": "val.jsonl.gz", "test": "test.jsonl.gz"}


@pytest.fixture
def raw_source(tmp_path: Path) -> Callable[..., Path]:
    """Return a function that places a committed fixture under `tmp_path/raw/<key>/`.

    The function takes the fixture folder, the source key and, for a source
    shipped as a zip, the archive name; the folder's files are then zipped
    into that archive with their paths kept, as the source publishes them.
    With `gzipped=True` each file is gzipped to `<name>.gz` instead.
    """

    def place(fixture: str, key: str, archive: str | None = None, gzipped: bool = False) -> Path:
        target = tmp_path / "raw" / key
        if gzipped:
            target.mkdir(parents=True)
            for path in sorted((FIXTURES / fixture).iterdir()):
                (target / f"{path.name}.gz").write_bytes(gzip.compress(path.read_bytes()))
            return target
        if archive is None:
            shutil.copytree(FIXTURES / fixture, target)
            return target
        target.mkdir(parents=True)
        with zipfile.ZipFile(target / archive, "w") as bundle:
            for path in sorted((FIXTURES / fixture).rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(FIXTURES / fixture).as_posix())
        return target

    return place


@pytest.fixture
def convert_raw(tmp_path: Path) -> Callable[..., dict[str, list[dict[str, Any]]]]:
    """Return a function that converts one raw-source entry and reads back its split files.

    The function takes the entry key, its converter, its source key and the
    entry fields that differ from a `finetune_only` entry with train, val and
    test splits; it returns the rows of every written split, keyed by split.
    """

    def run(key: str, converter: str, source: str, **fields: Any) -> dict[str, list[dict[str, Any]]]:
        entry = {
            "role": "finetune_only",
            "source": {"kind": "raw", "keys": [source]},
            "splits": dict(ALL_SPLITS),
            "labels": None,
            "suite": None,
            "language": "sl",
            "license": "cc-by-4.0",
            "converter": converter,
            **fields,
        }
        registry = {
            "roots": {
                "extracted": str(tmp_path / "extracted"),
                "raw": str(tmp_path / "raw"),
                "tasks": str(tmp_path / "tasks"),
            },
            "converters": {key.split("/")[0]: converter},
            "entries": {key: entry},
        }
        config = tmp_path / "tasks.yaml"
        config.write_text(yaml.safe_dump(registry))
        summary = convert_tasks(config, entry_keys=[key], max_workers=1, mlflow_enabled=False)
        assert not summary.failed, f"conversion of {key} failed"
        out = tmp_path / "tasks" / key
        rows = {}
        for split, name in entry["splits"].items():
            if (out / name).exists():
                with gzip.open(out / name, "rt", encoding="utf-8") as fh:
                    rows[split] = [json.loads(line) for line in fh]
        return rows

    return run
