"""Base extractor ABCs and extractor registry for the SLM4IE pipeline."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from slm4ie.data.schema import Document

# ===============================
# Registry
# ===============================

_REGISTRY: dict[str, type["BaseExtractor"]] = {}


# ===============================
# Extractor classes
# ===============================


class BaseExtractor(ABC):
    """Abstract base class for dataset extractors.

    Splits extraction into input enumeration (`iter_input_files`) and
    parsing an explicit input list (`extract_files`), so the writer can
    shard the list across worker processes. `extract` parses every
    discovered input in one pass.
    """

    @abstractmethod
    def iter_input_files(self, input_dir: Path) -> list[Path]:
        """Return the sorted inputs this extractor will read.

        Args:
            input_dir: Directory containing the raw source data.

        Returns:
            Input files (or dataset folders) in deterministic, sorted
                order. The full list is materialized so the writer can
                take its length and split it into shards.
        """

    @abstractmethod
    def extract_files(
        self,
        files: list[Path],
        source: str,
        domain: str,
        input_dir: Path,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Document]:
        """Yield Documents parsed from an explicit list of inputs.

        Args:
            files: Inputs to parse, in order.
            source: Dataset key assigned to every Document.
            domain: Domain label assigned to every Document.
            input_dir: Dataset root, used to resolve a metadata
                table that lives alongside the input files.
            metadata: Optional `metadata:` config block from
                datasets.yaml; consumed by extractors that support it.

        Yields:
            Extracted documents in unified schema format.
        """

    def extract(
        self,
        input_dir: Path,
        source: str,
        domain: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Document]:
        """Yield Documents from every input under input_dir.

        Args:
            input_dir: Directory containing the raw source data.
            source: Dataset key assigned to every Document.
            domain: Domain label assigned to every Document.
            metadata: Optional `metadata:` config block; consumed by
                extractors that support it.

        Yields:
            Extracted documents in unified schema format.
        """
        yield from self.extract_files(self.iter_input_files(input_dir), source, domain, input_dir, metadata)


# ===============================
# Registry functions
# ===============================


def register_extractor(
    name: str,
    cls: type[BaseExtractor],
) -> None:
    """Register an extractor class under the given name.

    Args:
        name: Registry key for the extractor.
        cls: Extractor class to register.
    """
    _REGISTRY[name] = cls


def get_extractor(name: str) -> BaseExtractor:
    """Return an instantiated extractor for the given name.

    Args:
        name: Registry key of the desired extractor.

    Returns:
        A new instance of the registered extractor.

    Raises:
        KeyError: If name is not found in the registry.
    """
    if name not in _REGISTRY:
        raise KeyError(f"No extractor registered under '{name}'. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]()
