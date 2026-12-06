"""HuggingFace Arrow dataset extractor for the SLM4IE pipeline.

Reads HuggingFace Dataset and DatasetDict objects that were
serialized to disk via dataset.save_to_disk(). The input_dir must
contain one subdirectory per dataset config (e.g. one per language
shard or split group).

Example:
    On-disk layout:

        input_dir/
          sl/                    # config 1 (e.g. C4 Slovene)
            dataset_info.json
            state.json
            data-00000-of-00001.arrow
          hr/                    # config 2 (e.g. C4 Croatian)
            ...

    Each row is a dict, e.g. for AllenAI C4:

        {
          "text": "Dober dan, kako ste?",
          "timestamp": datetime(2019, 4, 25, 12, 34, 56),
          "url": "https://example.com/page"
        }

    Schema mapping:
        text:        row["text"] (rows with empty/missing text
                     are skipped).
        source:      provided by caller.
        domain:      provided by caller.
        doc_id:      a natural key column when the row has one,
                     else positional (see below).
        metadata:    every other column (non-None), with
                     datetime/date values converted to ISO 8601
                     strings.
        annotations: not produced.

Document ids:
    Each row is probed for a natural key column in `NATURAL_ID_KEYS`
    order; the first present, non-empty value becomes `doc_id` and
    `native_id`, coerced to `str`. The column is also kept in
    `metadata`, so nothing is lost by using it as the id. Rows with no
    natural key get the positional id of
    `assembly.positional_doc_id` with the unit `<config>:<split>` (the
    config subdirectory name and the split name, the latter omitted
    for a bare `Dataset`) and the 0-based row index within that split,
    e.g. `default:train:00001234`; their `native_id` is None.

    Both schemes are deterministic for a given snapshot, replacing the
    orchestrator's positional `idx-` fallback, which varied with worker
    count and file-discovery order. Note that natural-key uniqueness is
    the source's to guarantee: a corpus with duplicate `url` values
    would yield duplicate `uid`s.
"""

import datetime
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets import load_from_disk

from slm4ie.data.extract.extractors import BaseExtractor, register_extractor
from slm4ie.data.extract.extractors.assembly import positional_doc_id, probe_doc_id, project_metadata
from slm4ie.data.schema import Document

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

#: Row columns probed, in priority order, for a natural document id
#: before falling back to a positional one. `url` is last: it is a
#: usable key for web corpora that ship no explicit id, but it is the
#: weakest guarantee of uniqueness.
NATURAL_ID_KEYS: tuple[str, ...] = (
    "id",
    "_id",
    "docid",
    "doc_id",
    "uid",
    "url",
)


# ===============================
# Helper functions
# ===============================


def _to_jsonable(value: Any) -> Any:
    """Convert non-JSON-native values to serializable equivalents.

    Currently handles datetime and date values (e.g. C4's timestamp
    column) by emitting ISO 8601 strings. Other values are returned
    unchanged.

    Args:
        value: Arbitrary value from a HuggingFace dataset row.

    Returns:
        A JSON-serializable representation of the value.
    """
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return value


# ===============================
# HuggingFace extractor
# ===============================


class HuggingFaceExtractor(BaseExtractor):
    """Extracts Documents from HuggingFace Arrow datasets saved to disk.

    Expects input_dir to contain config subdirectories, each saved
    via dataset.save_to_disk(). Handles both Dataset and DatasetDict
    objects. Every Document carries a deterministic `doc_id` — a
    natural key column when the row has one, else positional (see the
    module docstring). No annotations are produced; extra columns are
    stored in metadata.
    """

    def iter_input_files(self, input_dir: Path) -> list[Path]:
        """Return the Arrow config dirs in input_dir.

        Each immediate subdirectory of input_dir is a separate dataset
        config (e.g. a language shard) saved with save_to_disk().

        Args:
            input_dir: Directory whose subdirectories are Arrow datasets.

        Returns:
            The config dirs in sorted order.
        """
        return sorted(p for p in input_dir.iterdir() if p.is_dir())

    def extract_files(
        self,
        files: list[Path],
        source: str,
        domain: str,
        input_dir: Path,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Document]:
        """Yield Documents from the given Arrow config dirs.

        If loading a config dir fails, a warning is logged and that dir
        is skipped.

        Args:
            files: Arrow config dirs to read, in order.
            source: Dataset key assigned to every Document.
            domain: Domain label assigned to every Document.
            input_dir: Dataset root; unused, the dirs are given whole.
            metadata: Ignored; this extractor sources metadata from each
                row's columns.

        Yields:
            One document per non-empty row.
        """
        del input_dir, metadata

        # load and extract each config directory
        for config_dir in files:
            try:
                ds = load_from_disk(str(config_dir))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load dataset from %s: %s", config_dir, exc)
                continue

            yield from self._yield_from_dataset(ds, source, domain, config_dir.name)

    def _yield_from_dataset(
        self,
        ds: Any,
        source: str,
        domain: str,
        config: str,
    ) -> Iterator[Document]:
        """Yield Documents from a Dataset or DatasetDict.

        Args:
            ds: A Dataset or DatasetDict instance.
            source: Dataset key.
            domain: Domain label.
            config: Config subdirectory name, used to namespace
                positional doc_ids.

        Yields:
            One document per non-empty row.
        """
        # a DatasetDict yields per split, a bare Dataset has none
        if isinstance(ds.column_names, dict):
            for split in ds.keys():
                yield from self._yield_from_split(ds[split], source, domain, config, split)
        else:
            yield from self._yield_from_split(ds, source, domain, config, None)

    def _yield_from_split(
        self,
        split: Any,
        source: str,
        domain: str,
        config: str,
        split_name: str | None,
    ) -> Iterator[Document]:
        """Yield Documents from a single Dataset split.

        Args:
            split: A Dataset instance (single split).
            source: Dataset key.
            domain: Domain label.
            config: Config subdirectory name, used to namespace
                positional doc_ids.
            split_name: Split name for a DatasetDict;
                None for a bare Dataset, which omits the split segment
                from positional doc_ids.

        Yields:
            One document per non-empty row.
        """
        prefix = config if split_name is None else f"{config}:{split_name}"

        # enumerate skipped rows too, so a positional id stays pinned to its row offset
        for row_idx, row in enumerate(split):
            text = row.get("text") or ""
            if not text:
                continue

            # project the metadata and pick the document id
            metadata = project_metadata(row, exclude={"text"}, value_transform=_to_jsonable)
            native_id = probe_doc_id(row, NATURAL_ID_KEYS)
            doc_id = native_id if native_id is not None else positional_doc_id(prefix, row_idx)

            yield Document(
                text=text,
                source=source,
                domain=domain,
                doc_id=doc_id,
                native_id=native_id,
                metadata=metadata,
            )


register_extractor("huggingface", HuggingFaceExtractor)
