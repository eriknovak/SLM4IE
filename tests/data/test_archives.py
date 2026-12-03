"""Tests for slm4ie.data.archives module."""

import gzip
import io
import lzma
import tarfile
import zipfile
from pathlib import Path

import pytest
import zstandard

from slm4ie.data.archives import unpack_archives


class TestArchiveFormats:
    """Each recognized format unpacks in place through `unpack_archives`."""

    def test_extract_gzip(self, tmp_path: Path):
        """A single .jsonl.gz is decompressed next to itself, suffix stripped."""
        content = b'{"text": "hello world"}\n{"text": "foo"}\n'
        gz_path = tmp_path / "data.jsonl.gz"
        with gzip.open(gz_path, "wb") as f:
            f.write(content)

        assert unpack_archives(tmp_path) == [gz_path]
        assert (tmp_path / "data.jsonl").read_bytes() == content

    def test_extract_xz(self, tmp_path: Path):
        """A single .xz file is decompressed next to itself, suffix stripped."""
        xz_path = tmp_path / "sl.txt.xz"
        with lzma.open(xz_path, "wb") as f:
            f.write(b"xz content\n")

        unpack_archives(tmp_path)

        assert (tmp_path / "sl.txt").read_bytes() == b"xz content\n"

    def test_extract_zip(self, tmp_path: Path):
        """A .zip with an inner dir/file unpacks with its layout."""
        inner_content = b"some data\n"
        with zipfile.ZipFile(tmp_path / "archive.zip", "w") as zf:
            zf.writestr("inner_dir/file.txt", inner_content)

        unpack_archives(tmp_path)

        assert (tmp_path / "inner_dir" / "file.txt").read_bytes() == inner_content

    @pytest.mark.parametrize("name", ["archive.tgz", "archive.tar.gz"])
    def test_extract_tar_gz(self, tmp_path: Path, name: str):
        """Both gzip tar suffixes unpack their members."""
        source = tmp_path / "src"
        source.mkdir()
        (source / "source.txt").write_bytes(b"tgz content\n")
        with tarfile.open(tmp_path / name, "w:gz") as tf:
            tf.add(source / "source.txt", arcname="source.txt")

        unpack_archives(tmp_path)

        assert (tmp_path / "source.txt").read_bytes() == b"tgz content\n"

    def test_extract_tar_zst(self, tmp_path: Path):
        """A zstd tar streams its members out."""
        tar_bytes = io.BytesIO()
        with tarfile.open(fileobj=tar_bytes, mode="w") as tf:
            info = tarfile.TarInfo("zst/member.txt")
            payload = b"zst content\n"
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        (tmp_path / "archive.tar.zst").write_bytes(zstandard.ZstdCompressor().compress(tar_bytes.getvalue()))

        unpack_archives(tmp_path)

        assert (tmp_path / "zst" / "member.txt").read_bytes() == b"zst content\n"

    def test_extract_skips_if_already_extracted(self, tmp_path: Path):
        """Gz skip when output exists — don't overwrite."""
        expected_output = tmp_path / "data.jsonl"
        expected_output.write_bytes(b"original data\n")
        with gzip.open(tmp_path / "data.jsonl.gz", "wb") as f:
            f.write(b"new data\n")

        unpack_archives(tmp_path)

        assert expected_output.read_bytes() == b"original data\n"

    def test_unknown_format_is_ignored(self, tmp_path: Path):
        """A file with an unrecognized suffix is left alone."""
        (tmp_path / "archive.xyz").write_bytes(b"not an archive")
        assert unpack_archives(tmp_path) == []


class TestUnpackArchives:
    """Tests for unpack_archives (in-place archive extraction)."""

    def test_unzips_archive_in_place(self, tmp_path: Path):
        """A zip directly in the dir is extracted there and returned."""
        with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
            zf.writestr("inner/file.tsv", "a\tb\n")

        extracted = unpack_archives(tmp_path)

        assert extracted == [tmp_path / "data.zip"]
        assert (tmp_path / "inner" / "file.tsv").read_text(encoding="utf-8") == "a\tb\n"

    def test_no_archive_returns_empty(self, tmp_path: Path):
        """A directory with no recognized archive yields an empty list."""
        (tmp_path / "plain.tsv").write_text("x\n", encoding="utf-8")
        assert unpack_archives(tmp_path) == []

    def test_ignores_nested_archives(self, tmp_path: Path):
        """Archives in subdirectories are not searched (top level only)."""
        nested = tmp_path / "sub"
        nested.mkdir()
        with zipfile.ZipFile(nested / "deep.zip", "w") as zf:
            zf.writestr("x.txt", "y")
        assert unpack_archives(tmp_path) == []
