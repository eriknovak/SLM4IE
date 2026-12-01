"""Tests for the SuperGLUE backend (slm4ie/data/tasks/converters/superglue.py)."""

import gzip
import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from slm4ie.data.tasks.config import load_tasks_config
from slm4ie.data.tasks.run import ConvertContext, convert_entry, convert_tasks
from slm4ie.data.tasks.converters import superglue
from slm4ie.data.tasks.converters.superglue import DEFAULT_VARIANT, SuperglueConverter, coerce_bool

pytestmark = pytest.mark.dependency_groups()

#: The repository's task registry, whose label lists the converter must honour.
TASKS_YAML = Path(__file__).parents[4] / "configs" / "data" / "tasks.yaml"

#: Per subtask: the directory, a valid record and records with no usable label.
SUBTASK_FIXTURES: dict[str, dict[str, Any]] = {
    "nli/cb": {
        "dir": "CB",
        "valid": {"premise": "P", "hypothesis": "H", "label": "entailment"},
        "bad_labels": [None, "", "unknown"],
    },
    "nli/rte": {
        "dir": "RTE",
        "valid": {"premise": "P", "hypothesis": "H", "label": "not_entailment"},
        "bad_labels": [None, "neutral"],
    },
    "qa/boolq": {
        "dir": "BoolQ",
        "valid": {"passage": "P", "question": "Q", "label": True},
        "bad_labels": [None, "maybe", 2, -1, 0.5],
    },
    "coref/wsc": {
        "dir": "WSC",
        "valid": {
            "text": "Janez je rekel, da on pride.",
            "target": {"span1_text": "Janez", "span2_text": "on"},
            "label": False,
        },
        "bad_labels": [None, "maybe"],
    },
    "commonsense/copa": {
        "dir": "COPA",
        "valid": {"premise": "P", "choice1": "A", "choice2": "B", "question": "cause", "label": 1},
        "bad_labels": [None, 2, "x", True],
    },
}


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    """Write *records* as JSONL to *path*, creating parents.

    Args:
        path: Destination path.
        records: Records to serialize.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False))
            fh.write("\n")


def _read_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    """Read a gzipped JSONL file into a list.

    Args:
        path: Gzipped JSONL path.

    Returns:
        Decoded records.
    """
    out: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_tasks_yaml(
    tmp_path: Path, bundle_key: str, task: str, dataset: str, labels: list[Any], role: str = "held_out"
) -> Path:
    """Build a single-entry tasks.yaml pointing at a raw SuperGLUE bundle.

    A `held_out` entry declares only `val`/`test` splits, as the registry's
    SuperGLUE-SL entries do; any other role also declares `train`.

    Args:
        tmp_path: pytest tmp_path root.
        bundle_key: Subdirectory name under `raw/<bundle_key>/`.
        task: Task family (e.g. `nli`).
        dataset: Dataset name (e.g. `cb`).
        labels: Label allow-list declared on the entry.
        role: The entry's role.

    Returns:
        Path to the written tasks.yaml.
    """
    extracted = tmp_path / "extracted"
    raw = tmp_path / "raw"
    tasks_root = tmp_path / "tasks"
    extracted.mkdir(parents=True, exist_ok=True)
    (raw / bundle_key).mkdir(parents=True, exist_ok=True)
    tasks_root.mkdir(parents=True, exist_ok=True)

    splits = {"val": "val.jsonl.gz", "test": "test.jsonl.gz"}
    if role != "held_out":
        splits = {"train": "train.jsonl.gz", **splits}
    tasks_yaml = {
        "roots": {"extracted": str(extracted), "raw": str(raw), "tasks": str(tasks_root)},
        "converters": {
            "nli": "superglue",
            "qa": "superglue",
            "coref": "superglue",
            "wsd": "superglue",
            "commonsense": "superglue",
        },
        "entries": {
            f"{task}/{dataset}": {
                "role": role,
                "source": {"kind": "raw", "keys": [bundle_key]},
                "splits": splits,
                "labels": labels,
                "suite": "superglue_sl",
                "language": "sl",
                "license": "cc-by-4.0",
            },
        },
    }
    config_path = tmp_path / "tasks.yaml"
    config_path.write_text(yaml.safe_dump(tasks_yaml))
    return config_path


def _make_subtask_layout(
    raw_dir: Path,
    bundle_key: str,
    subtask_dir: str,
    splits: Dict[str, List[Dict[str, Any]]],
) -> None:
    """Build a fake SuperGLUE-SL subtask tree under the HumanT variant.

    Args:
        raw_dir: Root of the raw bundle directory.
        bundle_key: Subdirectory under ``raw/`` holding the bundle.
        subtask_dir: Canonical SuperGLUE subtask name (e.g. ``CB``).
        splits: Mapping ``{split: [records]}`` written as
            ``<bundle>/SuperGLUE-HumanT/<Subtask>/<split>.jsonl``.
    """
    variant_root = raw_dir / bundle_key / "SuperGLUE-HumanT"
    for split, records in splits.items():
        _write_jsonl(variant_root / subtask_dir / f"{split}.jsonl", records)


def _convert(config_path: Path, key: str, variant: str = DEFAULT_VARIANT) -> dict[str, int] | None:
    """Convert one entry of *config_path* through the run loop's `convert_entry`.

    Args:
        config_path: Path to a tasks.yaml written by `_write_tasks_yaml`.
        key: Entry key `<task>/<dataset>`.
        variant: SuperGLUE-SL variant to read.

    Returns:
        The per-split counts `convert_entry` returns.
    """
    config = load_tasks_config(config_path)
    entry = next(e for e in config.entries if f"{e.task}/{e.dataset}" == key)
    return convert_entry(
        key,
        entry=entry,
        roots=config.roots,
        ctx=ConvertContext({"variant": variant}),
        converter=SuperglueConverter(),
        force=True,
    )


def _read_splits(out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Read every split file written under *out_dir*.

    Args:
        out_dir: The entry's output directory.

    Returns:
        Mapping `{split: records}` for each `<split>.jsonl.gz` present.
    """
    return {path.name.removesuffix(".jsonl.gz"): _read_jsonl_gz(path) for path in sorted(out_dir.glob("*.jsonl.gz"))}


def _read_rows(out_dir: Path) -> list[dict[str, Any]]:
    """Read the records of every split written under *out_dir*.

    Args:
        out_dir: The entry's output directory.

    Returns:
        The records of all splits, in split-name order.
    """
    return [row for rows in _read_splits(out_dir).values() for row in rows]


def _registry_labels(key: str) -> list[Any]:
    """Return the label list the repository registry declares for *key*.

    Args:
        key: Entry key `<task>/<dataset>`.

    Returns:
        The entry's `labels` list.
    """
    return yaml.safe_load(TASKS_YAML.read_text())["entries"][key]["labels"]


def _is_allowed(label: Any, labels: list[Any]) -> bool:
    """Return whether *label* equals one of *labels* with the same type.

    The type check keeps `True` from passing as COPA's `1`.

    Args:
        label: A written example's label.
        labels: The registry's label list.

    Returns:
        True when *label* is in *labels* with a matching type.
    """
    return any(type(label) is type(allowed) and label == allowed for allowed in labels)


def _records_with_labels(key: str) -> list[dict[str, Any]]:
    """Build one valid record and one record per bad label for subtask *key*.

    Args:
        key: Entry key `<task>/<dataset>` in `SUBTASK_FIXTURES`.

    Returns:
        The valid record first, then the records with a missing or bad label.
    """
    fixture = SUBTASK_FIXTURES[key]
    records = [{"idx": 0, **fixture["valid"]}]
    for offset, bad in enumerate(fixture["bad_labels"], start=1):
        record = {**fixture["valid"], "idx": offset}
        if bad is None:
            record.pop("label")
        else:
            record["label"] = bad
        records.append(record)
    return records


def _multirc_passage(labels: list[Any]) -> dict[str, Any]:
    """Build one MultiRC passage with one question and an answer per label.

    Args:
        labels: Answer labels; None leaves the answer unlabelled.

    Returns:
        A native MultiRC record.
    """
    answers = []
    for idx, label in enumerate(labels):
        answer = {"idx": idx, "text": f"odgovor {idx}"}
        if label is not None:
            answer["label"] = label
        answers.append(answer)
    question = {"idx": 0, "question": "Kam gre Janez?", "answers": answers}
    return {"idx": 0, "passage": {"text": "Janez gre v trgovino.", "questions": [question]}}


def _cb_records(prefix: str, count: int, labelled: bool = True) -> list[dict[str, Any]]:
    """Build *count* CB records whose premise names *prefix* and the position.

    Args:
        prefix: Text that marks the source split in each premise.
        count: Number of records.
        labelled: Whether the records carry a gold label.

    Returns:
        The CB records, `idx` restarting at 0 as in the source files.
    """
    records = []
    for idx in range(count):
        record = {"idx": idx, "premise": f"{prefix} {idx}", "hypothesis": "H"}
        if labelled:
            record["label"] = "entailment"
        records.append(record)
    return records


def _write_zip_bundle(
    bundle_dir: Path, variant_dir: str, subtask_dir: str, splits: dict[str, list[dict[str, Any]]]
) -> None:
    """Write a downloaded-style `<variant_dir>.zip` with `json/<Subtask>/<split>.jsonl` members.

    Args:
        bundle_dir: The raw bundle directory (`raw/superglue_sl`).
        variant_dir: Zip name without the suffix (e.g. `SuperGLUE-HumanT`).
        subtask_dir: Canonical subtask name (e.g. `CB`).
        splits: Mapping `{split: records}` written as members.
    """
    bundle_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_dir / f"{variant_dir}.zip", "w") as zf:
        for split, records in splits.items():
            body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            zf.writestr(f"json/{subtask_dir}/{split}.jsonl", body)


class TestDropsUnlabelledRecords:
    """A record without a recognised gold label is dropped, never defaulted."""

    @pytest.mark.parametrize("key", sorted(SUBTASK_FIXTURES))
    def test_bad_labels_dropped(self, tmp_path: Path, key: str) -> None:
        """Only the record with a valid label is written, for every subtask."""
        _make_subtask_layout(
            tmp_path / "raw", "superglue_sl", SUBTASK_FIXTURES[key]["dir"], {"val": _records_with_labels(key)}
        )
        task, dataset = key.split("/")
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", task, dataset, _registry_labels(key))
        _convert(config_path, key)

        rows = _read_rows(tmp_path / "tasks" / task / dataset)
        assert [row["label"] for row in rows] == [SUBTASK_FIXTURES[key]["valid"]["label"]]

    def test_multirc_drops_only_the_unlabelled_answer(self, tmp_path: Path) -> None:
        """An unlabelled MultiRC answer is dropped; its passage's other answers stay."""
        _make_subtask_layout(tmp_path / "raw", "superglue_sl", "MultiRC", {"val": [_multirc_passage([1, None, 0])]})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "multirc", [True, False])
        _convert(config_path, "qa/multirc")

        rows = _read_rows(tmp_path / "tasks" / "qa" / "multirc")
        assert sorted(row["label"] for row in rows) == [False, True]

    def test_drop_count_logged(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """The drops are logged at warning with the entry key, the count and the source file."""
        records = _records_with_labels("qa/boolq")
        _make_subtask_layout(tmp_path / "raw", "superglue_sl", "BoolQ", {"val": records})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "boolq", [True, False])
        with caplog.at_level(logging.WARNING, logger=superglue.__name__):
            _convert(config_path, "qa/boolq")

        source = tmp_path / "raw" / "superglue_sl" / "SuperGLUE-HumanT" / "BoolQ" / "val.jsonl"
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any("qa/boolq" in m and f"dropped {len(records) - 1} " in m and str(source) in m for m in warnings)


class TestCountsLogged:
    """The rebuild log reports what each source file contributed."""

    def test_multirc_logs_labelled_passages(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """MultiRC logs its kept answers and the passages with at least one gold label."""
        passages = [_multirc_passage([1, 0]), _multirc_passage([None, None]), _multirc_passage([1, None])]
        _make_subtask_layout(tmp_path / "raw", "superglue_sl", "MultiRC", {"val": passages})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "multirc", [True, False])
        with caplog.at_level(logging.INFO, logger=superglue.__name__):
            _convert(config_path, "qa/multirc")

        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any(
            "qa/multirc: kept 3 example(s) from 2 labelled record(s) of source split 'val'" in m for m in messages
        )


class TestLabelsFromRegistry:
    """Every written example carries a label from the registry's list."""

    @pytest.mark.parametrize("key", [*sorted(SUBTASK_FIXTURES), "qa/multirc"])
    def test_written_labels_in_registry(self, tmp_path: Path, key: str) -> None:
        """Written labels are drawn from the entry's `labels`, type included."""
        if key == "qa/multirc":
            subtask_dir, records = "MultiRC", [_multirc_passage([1, 0, None, "maybe", "true", 2, -1])]
        else:
            subtask_dir, records = SUBTASK_FIXTURES[key]["dir"], _records_with_labels(key)
        _make_subtask_layout(tmp_path / "raw", "superglue_sl", subtask_dir, {"val": records})
        task, dataset = key.split("/")
        labels = _registry_labels(key)
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", task, dataset, labels)
        _convert(config_path, key)

        rows = _read_rows(tmp_path / "tasks" / task / dataset)
        assert rows
        assert all(_is_allowed(row["label"], labels) for row in rows)


class TestRegistryHasNoWic:
    """WiC is in neither SuperGLUE-SL bundle, so the registry declares no entry for it."""

    def test_wic_conversion_writes_nothing(self, tmp_path: Path) -> None:
        """Asking for `wsd/wic` is refused before any split is written."""
        registry = yaml.safe_load(TASKS_YAML.read_text())
        registry["roots"] = {key: str(tmp_path / key) for key in ("extracted", "raw", "tasks")}
        config_path = tmp_path / "tasks.yaml"
        config_path.write_text(yaml.safe_dump(registry))
        with pytest.raises(KeyError, match="wsd/wic"):
            convert_tasks(config_path, entry_keys=["wsd/wic"], max_workers=1, mlflow_enabled=False)
        assert not (tmp_path / "tasks").exists()


class TestZipBundles:
    """The downloaded zips are read in place when no unpacked directory exists."""

    def test_missing_bundle_raises(self, tmp_path: Path) -> None:
        """With neither a variant directory nor its zip, conversion raises FileNotFoundError."""
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        with pytest.raises(FileNotFoundError, match="SuperGLUE"):
            _convert(config_path, "nli/cb")

    def test_reads_subtask_from_zip(self, tmp_path: Path) -> None:
        """A CB zip converts its labelled train and val records and writes nothing under raw/."""
        bundle = tmp_path / "raw" / "superglue_sl"
        _write_zip_bundle(
            bundle, "SuperGLUE-HumanT", "CB", {"train": _cb_records("train", 4), "val": _cb_records("val", 3)}
        )
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        _convert(config_path, "nli/cb")

        rows = _read_rows(tmp_path / "tasks" / "nli" / "cb")
        assert len(rows) == 7
        assert [path.name for path in bundle.iterdir()] == ["SuperGLUE-HumanT.zip"]

    def test_variant_picks_its_zip(self, tmp_path: Path) -> None:
        """With both zips present, the googlemt variant reads the GoogleMT zip."""
        bundle = tmp_path / "raw" / "superglue_sl"
        _write_zip_bundle(bundle, "SuperGLUE-HumanT", "CB", {"val": _cb_records("human", 2)})
        _write_zip_bundle(bundle, "SuperGLUE-GoogleMT", "CB", {"val": _cb_records("google", 5)})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        _convert(config_path, "nli/cb", variant="googlemt")

        rows = _read_rows(tmp_path / "tasks" / "nli" / "cb")
        assert sorted(row["premise"] for row in rows) == [f"google {i}" for i in range(5)]

    def test_multirc_keyed_layout(self, tmp_path: Path) -> None:
        """MultiRC questions and answers keyed by index, with decimal label strings, all convert."""
        answers = {
            "0": {"idx": "13.0", "text": "a", "label": "0,0"},
            "1": {"idx": "14.0", "text": "b", "label": "1.0"},
            "2": {"idx": "15.0", "text": "c", "label": 0.0},
            "3": {"idx": "16.0", "text": "d"},
        }
        passage = {"passage": {"text": "P", "questions": {"3": {"idx": "3.0", "question": "Q", "answers": answers}}}}
        _write_zip_bundle(tmp_path / "raw" / "superglue_sl", "SuperGLUE-HumanT", "MultiRC", {"val": [passage]})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "multirc", [True, False])
        _convert(config_path, "qa/multirc")

        rows = _read_rows(tmp_path / "tasks" / "qa" / "multirc")
        assert sorted(row["label"] for row in rows) == [False, False, True]
        assert len({row["id"] for row in rows}) == 3


class TestConvertNli:
    """End-to-end tests for the NLI (CB / RTE) family."""

    def test_cb_records_match_schema(self, tmp_path: Path) -> None:
        """Converted CB records satisfy NliExample."""
        _make_subtask_layout(
            tmp_path / "raw",
            "superglue_sl",
            "CB",
            {
                "val": [
                    {"idx": 0, "premise": "Misli, da je doma.", "hypothesis": "Je doma.", "label": "entailment"},
                    {
                        "idx": 1,
                        "premise": "Pravi, da bo prisel.",
                        "hypothesis": "Ne bo prisel.",
                        "label": "contradiction",
                    },
                ],
            },
        )
        config_path = _write_tasks_yaml(
            tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral", "contradiction"]
        )
        convert_tasks(config_path, entry_keys=["nli/cb"], max_workers=1)

        rows = _read_rows(tmp_path / "tasks" / "nli" / "cb")
        assert len(rows) == 2
        assert set(rows[0].keys()) == {"id", "premise", "hypothesis", "label"}
        assert rows[0]["label"] in {"entailment", "contradiction"}


class TestConvertBoolq:
    """End-to-end test for the BoolQ converter."""

    def test_boolq_records_match_schema(self, tmp_path: Path) -> None:
        """Converted BoolQ records satisfy QaBooleanExample."""
        _make_subtask_layout(
            tmp_path / "raw",
            "superglue_sl",
            "BoolQ",
            {
                "val": [
                    {
                        "idx": 5,
                        "passage": "Janez gre v trgovino vsak teden.",
                        "question": "Ali gre Janez v trgovino?",
                        "label": True,
                    },
                ],
            },
        )
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "boolq", [True, False])
        convert_tasks(config_path, entry_keys=["qa/boolq"], max_workers=1)

        rows = _read_rows(tmp_path / "tasks" / "qa" / "boolq")
        assert set(rows[0].keys()) == {"id", "passage", "question", "label"}
        assert isinstance(rows[0]["label"], bool)


class TestConvertMultirc:
    """MultiRC flattens nested answers into one row per (passage, q, a)."""

    def test_multirc_flatten(self, tmp_path: Path) -> None:
        """Each answer becomes its own QaBooleanExample row."""
        _make_subtask_layout(
            tmp_path / "raw",
            "superglue_sl",
            "MultiRC",
            {
                "val": [
                    {
                        "idx": 0,
                        "passage": {
                            "text": "Janez gre v trgovino.",
                            "questions": [
                                {
                                    "idx": 0,
                                    "question": "Kam gre Janez?",
                                    "answers": [
                                        {"idx": 0, "text": "v trgovino", "label": 1},
                                        {"idx": 1, "text": "domov", "label": 0},
                                    ],
                                },
                            ],
                        },
                    },
                ],
            },
        )
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "multirc", [True, False])
        convert_tasks(config_path, entry_keys=["qa/multirc"], max_workers=1)

        rows = _read_rows(tmp_path / "tasks" / "qa" / "multirc")
        assert {r["label"] for r in rows} == {True, False}
        for record in rows:
            assert set(record.keys()) == {"id", "passage", "question", "label"}
            assert record["passage"] == "Janez gre v trgovino."


class TestSplitsFromLabelledSources:
    """Output splits come from the labelled source train and val files only."""

    def _bundle(self, tmp_path: Path) -> None:
        """Write a CB bundle with labelled train and val and an unlabelled test.

        Args:
            tmp_path: pytest tmp_path root.
        """
        _make_subtask_layout(
            tmp_path / "raw",
            "superglue_sl",
            "CB",
            {
                "train": _cb_records("train", 40),
                "val": _cb_records("val", 20),
                "test": _cb_records("test", 30, labelled=False),
            },
        )

    def test_held_out_pools_train_and_val(self, tmp_path: Path) -> None:
        """A held-out entry writes only val and test, and their union is the labelled records."""
        self._bundle(tmp_path)
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        _convert(config_path, "nli/cb")

        splits = _read_splits(tmp_path / "tasks" / "nli" / "cb")
        assert set(splits) == {"val", "test"}
        assert all(splits.values())
        premises = sorted(row["premise"] for rows in splits.values() for row in rows)
        assert premises == sorted([f"train {i}" for i in range(40)] + [f"val {i}" for i in range(20)])

    def test_pooled_ids_are_unique(self, tmp_path: Path) -> None:
        """Records of source train and val with the same `idx` keep distinct ids."""
        self._bundle(tmp_path)
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        _convert(config_path, "nli/cb")

        ids = [row["id"] for row in _read_rows(tmp_path / "tasks" / "nli" / "cb")]
        assert len(ids) == len(set(ids)) == 60

    def test_repeated_source_idx_keeps_ids_unique(self, tmp_path: Path) -> None:
        """Records that repeat an `idx` within one source file still get distinct ids."""
        records = [{**record, "idx": 2} for record in _cb_records("val", 3)]
        _make_subtask_layout(tmp_path / "raw", "superglue_sl", "CB", {"val": records})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        _convert(config_path, "nli/cb")

        ids = [row["id"] for row in _read_rows(tmp_path / "tasks" / "nli" / "cb")]
        assert len(ids) == len(set(ids)) == 3

    def test_assignment_is_stable_across_runs(self, tmp_path: Path) -> None:
        """A second run assigns every record to the same split."""
        self._bundle(tmp_path)
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        out_dir = tmp_path / "tasks" / "nli" / "cb"
        _convert(config_path, "nli/cb")
        first = _read_splits(out_dir)
        _convert(config_path, "nli/cb")
        assert _read_splits(out_dir) == first

    def test_unlabelled_test_source_never_read(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """No record of the source test file reaches a split, and nothing reports reading it."""
        self._bundle(tmp_path)
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"])
        with caplog.at_level(logging.WARNING, logger=superglue.__name__):
            _convert(config_path, "nli/cb")

        rows = _read_rows(tmp_path / "tasks" / "nli" / "cb")
        assert not [row for row in rows if row["premise"].startswith("test ")]
        assert not [r for r in caplog.records if "test.jsonl" in r.getMessage()]

    def test_multirc_passage_sits_in_one_split(self, tmp_path: Path) -> None:
        """Every answer of a MultiRC passage lands in the same split."""
        passages = []
        for idx in range(20):
            passage = _multirc_passage([1, 0, 1, 0])
            passage["idx"] = idx
            passage["passage"]["text"] = f"passage {idx}"
            passages.append(passage)
        _make_subtask_layout(tmp_path / "raw", "superglue_sl", "MultiRC", {"val": passages})
        config_path = _write_tasks_yaml(tmp_path, "superglue_sl", "qa", "multirc", [True, False])
        _convert(config_path, "qa/multirc")

        splits = _read_splits(tmp_path / "tasks" / "qa" / "multirc")
        split_of: dict[str, set[str]] = {}
        for split, rows in splits.items():
            for row in rows:
                split_of.setdefault(row["passage"], set()).add(split)
        assert len(split_of) == 20
        assert all(len(names) == 1 for names in split_of.values())
        assert splits["val"] and splits["test"]

    def test_finetune_entry_keeps_train(self, tmp_path: Path) -> None:
        """An entry with a train split keeps source train and splits source val into val and test."""
        self._bundle(tmp_path)
        config_path = _write_tasks_yaml(
            tmp_path, "superglue_sl", "nli", "cb", ["entailment", "neutral"], role="finetune_and_eval"
        )
        _convert(config_path, "nli/cb")

        splits = _read_splits(tmp_path / "tasks" / "nli" / "cb")
        assert sorted(row["premise"] for row in splits["train"]) == sorted(f"train {i}" for i in range(40))
        eval_premises = sorted(row["premise"] for split in ("val", "test") for row in splits[split])
        assert eval_premises == sorted(f"val {i}" for i in range(20))
        assert splits["val"] and splits["test"]


class TestCoerceBool:
    """Unit tests for `coerce_bool`."""

    @pytest.mark.parametrize("value", [True, 1, 1.0, "1", "1.0", "1,0", "true", "TRUE", " yes ", "y", "t"])
    def test_truthy(self, value: object) -> None:
        """Recognized truthy spellings coerce to True."""
        assert coerce_bool(value) is True

    @pytest.mark.parametrize("value", [False, 0, 0.0, "0", "0.0", "0,0", "false", "FALSE", " no ", "n", "f"])
    def test_falsy(self, value: object) -> None:
        """Recognized falsy spellings coerce to False."""
        assert coerce_bool(value) is False

    @pytest.mark.parametrize("value", [None, "", "maybe", "2", "2.0", "0,5", "nan", 2, -1, 0.5, [], {}])
    def test_unrecognized_returns_none(self, value: object) -> None:
        """Unrecognized values return None rather than a coerced bool."""
        assert coerce_bool(value) is None
