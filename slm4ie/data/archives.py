"""Archive decompression utilities for dataset files."""

import gzip
import logging
import lzma
import shutil
import tarfile
import zipfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

import zstandard
from tqdm import tqdm

from slm4ie.utils.parallel import workers_quiet

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

#: A decompressing reader over a raw byte stream.
Opener = Callable[[IO[bytes]], IO[bytes]]


def _open_gzip(raw: IO[bytes]) -> IO[bytes]:
    return gzip.GzipFile(fileobj=raw, mode="rb")  # type: ignore[return-value]


def _open_zstd(raw: IO[bytes]) -> IO[bytes]:
    return zstandard.ZstdDecompressor().stream_reader(raw)  # type: ignore[return-value]


def _open_xz(raw: IO[bytes]) -> IO[bytes]:
    return lzma.open(raw, "rb")  # type: ignore[return-value]


#: Compressed tar archives, streamed through `tarfile`, by filename suffix.
_TAR_OPENERS: dict[str, Opener] = {
    ".tar.gz": _open_gzip,
    ".tgz": _open_gzip,
    ".tar.zst": _open_zstd,
    ".tar.zstd": _open_zstd,
}

#: Single compressed files, decompressed next to the archive with the suffix stripped.
_SINGLE_FILE_OPENERS: dict[str, Opener] = {".gz": _open_gzip, ".xz": _open_xz}

#: Every recognized suffix, multi-part suffixes first so `.tar.gz` wins over `.gz`.
_ARCHIVE_SUFFIXES = (*_TAR_OPENERS, ".zip", *_SINGLE_FILE_OPENERS)

# ===============================
# Helpers
# ===============================


@contextmanager
def _read_with_progress(archive_path: Path) -> Generator[IO[bytes]]:
    """Open *archive_path* for binary reading behind a byte progress bar.

    Args:
        archive_path: The file to read.

    Yields:
        The wrapped binary file handle.
    """
    with open(archive_path, "rb") as raw:
        with tqdm.wrapattr(
            raw,
            "read",
            total=archive_path.stat().st_size,
            unit="B",
            unit_scale=True,
            desc=archive_path.name,
            disable=workers_quiet(),
        ) as wrapped:
            yield wrapped  # type: ignore[misc]


def _decompress_file(archive_path: Path, output_dir: Path, opener: Opener) -> None:
    """Decompress a single-file archive, skipping it when the output already exists.

    Args:
        archive_path: The `.gz` or `.xz` file.
        output_dir: Directory to write the decompressed file into; its name
            is the archive name with the last suffix stripped.
        opener: Wraps the raw byte stream in a decompressing reader.
    """
    output_path = output_dir / archive_path.stem
    if output_path.exists():
        logger.info("Skipping extraction, output already exists: %s", output_path)
        return
    with _read_with_progress(archive_path) as raw, opener(raw) as f_in, open(output_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def _unpack_tar(archive_path: Path, output_dir: Path, opener: Opener) -> None:
    """Stream a compressed tar into *output_dir* with the `data` filter, never materializing the tar.

    Args:
        archive_path: The gzip or zstd tar archive.
        output_dir: Directory to extract the members into.
        opener: Wraps the raw byte stream in a decompressing reader.
    """
    with _read_with_progress(archive_path) as raw, opener(raw) as reader:
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            tf.extractall(output_dir, filter="data")


def _unpack_zip(archive_path: Path, output_dir: Path) -> None:
    """Extract every member of a zip into *output_dir*, behind a per-member bar.

    `ZipFile.extract` drops absolute and `..` path parts, so no member lands
    outside *output_dir*.

    Args:
        archive_path: The `.zip` file.
        output_dir: Directory to extract the members into.
    """
    with zipfile.ZipFile(archive_path) as zf:
        for member in tqdm(zf.infolist(), desc=archive_path.name, unit="file", disable=workers_quiet()):
            zf.extract(member, output_dir)


def _extract_archive(archive_path: Path, output_dir: Path) -> None:
    """Extract one archive into *output_dir*, by its filename suffix.

    Args:
        archive_path: A file whose name ends in one of `_ARCHIVE_SUFFIXES`.
        output_dir: Directory to extract into.
    """
    logger.info("Extracting %s -> %s", archive_path, output_dir)
    name = archive_path.name
    tar_suffix = next((suffix for suffix in _TAR_OPENERS if name.endswith(suffix)), None)
    if tar_suffix is not None:
        _unpack_tar(archive_path, output_dir, _TAR_OPENERS[tar_suffix])
    elif name.endswith(".zip"):
        _unpack_zip(archive_path, output_dir)
    else:
        _decompress_file(archive_path, output_dir, _SINGLE_FILE_OPENERS[archive_path.suffix])


# ===============================
# Public API
# ===============================


def unpack_archives(raw_dir: Path) -> list[Path]:
    """Extract every archive sitting directly in a raw directory, in place.

    Gzip and zstd tar archives stream through `tarfile` with the `data`
    filter, behind a byte progress bar; a zip unpacks member by member; a
    single `.gz` or `.xz` file is decompressed next to itself with the
    suffix stripped, and skipped when that file already exists. Nested
    directories are not searched, and a container archive is unpacked on
    every call, so callers guard the call when its files are already there.

    Args:
        raw_dir: Directory holding the downloaded archive(s).

    Returns:
        The archive paths that were extracted, in sorted order
            (empty when `raw_dir` holds no recognized archive).
    """
    # find the archives, then extract each in place
    archives = sorted(path for path in raw_dir.iterdir() if path.is_file() and path.name.endswith(_ARCHIVE_SUFFIXES))
    for archive in archives:
        _extract_archive(archive, raw_dir)
    return archives
