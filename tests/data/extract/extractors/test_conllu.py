"""Tests for ConlluExtractor."""

import textwrap
from pathlib import Path
from typing import List

import pytest

from slm4ie.data.extract.extractors.conllu import ConlluExtractor
from slm4ie.data.schema import Document

pytestmark = pytest.mark.dependency_groups()


# ---------------------------------------------------------------------------
# Shared test fixtures / constants
# ---------------------------------------------------------------------------

SENTENCE_1 = textwrap.dedent("""\
    # newdoc id = doc1
    # sent_id = doc1.s1
    # text = Predsednik je odprl sejo.
    1\tPredsednik\tpredsednik\tNOUN\tNcmsn\tCase=Nom|Gender=Masc|Number=Sing\t3\tnsubj\t_\tNER=O
    2\tje\tbiti\tAUX\tVa-r3s-n\tMood=Ind|Number=Sing|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin\t3\taux\t_\tNER=O
    3\todprl\todpreti\tVERB\tVmep-sm\tGender=Masc|Number=Sing|VerbForm=Part\t0\troot\t_\tNER=O
    4\tsejo\tseja\tNOUN\tNcfsa\tCase=Acc|Gender=Fem|Number=Sing\t3\tobj\t_\tNER=O
    5\t.\t.\tPUNCT\tZ\t_\t3\tpunct\t_\tNER=O
""")

SENTENCE_2 = textwrap.dedent("""\
    # sent_id = doc1.s2
    # text = Seja se je začela ob devetih.
    1\tSeja\tseja\tNOUN\tNcfsn\tCase=Nom|Gender=Fem|Number=Sing\t4\tnsubj\t_\tNER=O
    2\tse\tsebe\tPRON\tPx------y\t_\t4\texpl\t_\tNER=O
    3\tje\tbiti\tAUX\tVa-r3s-n\tMood=Ind|Number=Sing|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin\t4\taux\t_\tNER=O
    4\tzačela\tzačeti\tVERB\tVmep-sf\tGender=Fem|Number=Sing|VerbForm=Part\t0\troot\t_\tNER=O
    5\tob\tob\tADP\tSl\tCase=Loc\t4\tobl\t_\tNER=O
    6\tdevetih\tdevet\tNUM\tMl-pl\tCase=Loc|Number=Plur\t5\tnmod\t_\tNER=O
    7\t.\t.\tPUNCT\tZ\t_\t4\tpunct\t_\tNER=O
""")

# `SENTENCE_2` opens a fresh CoNLL-U newdoc so the two sentences land in
# separate documents when concatenated. Used by the multi-newdoc tests.
SENTENCE_2_NEWDOC = "# newdoc id = doc2\n" + SENTENCE_2

# Two sentences sharing a single newdoc — one Document with 12 tokens.
ONE_NEWDOC_TWO_SENTENCES = SENTENCE_1 + "\n" + SENTENCE_2

# Two newdoc blocks — two Documents, one per block.
TWO_NEWDOCS = SENTENCE_1 + "\n" + SENTENCE_2_NEWDOC

# Sentences with no newdoc marker and flat (non-hierarchical) sent_ids
# — per-file fallback kicks in. (Sent_ids without a `.` disable the
# sent_id-prefix heuristic.)
NO_NEWDOC_MARKER = textwrap.dedent("""\
    # sent_id = s1
    # text = Prva poved.
    1\tPrva\tprv\tADJ\tAgpfsn\tCase=Nom|Gender=Fem|Number=Sing\t2\tamod\t_\t_
    2\tpoved\tpoved\tNOUN\tNcfsn\tCase=Nom|Gender=Fem|Number=Sing\t0\troot\t_\t_
    3\t.\t.\tPUNCT\tZ\t_\t2\tpunct\t_\t_

    # sent_id = s2
    # text = Druga poved.
    1\tDruga\tdrug\tADJ\tAgpfsn\tCase=Nom|Gender=Fem|Number=Sing\t2\tamod\t_\t_
    2\tpoved\tpoved\tNOUN\tNcfsn\tCase=Nom|Gender=Fem|Number=Sing\t0\troot\t_\t_
    3\t.\t.\tPUNCT\tZ\t_\t2\tpunct\t_\t_
""")

# Solar-style: no newdoc markers, hierarchical sent_ids whose
# leading dot-separated component identifies the essay. Two essays.
SOLAR_STYLE_TWO_ESSAYS = textwrap.dedent("""\
    # sent_id = solar1.1.1
    # text = Prva poved prvega eseja.
    1\tPrva\tprv\tADJ\tAgpfsn\t_\t2\tamod\t_\t_
    2\tpoved\tpoved\tNOUN\tNcfsn\t_\t0\troot\t_\t_
    3\tprvega\tprv\tADJ\tAgpmsg\t_\t4\tamod\t_\t_
    4\teseja\tesej\tNOUN\tNcmsg\t_\t2\tnmod\t_\t_
    5\t.\t.\tPUNCT\tZ\t_\t2\tpunct\t_\t_

    # sent_id = solar1.2.1
    # text = Druga poved prvega eseja.
    1\tDruga\tdrug\tADJ\tAgpfsn\t_\t2\tamod\t_\t_
    2\tpoved\tpoved\tNOUN\tNcfsn\t_\t0\troot\t_\t_
    3\tprvega\tprv\tADJ\tAgpmsg\t_\t4\tamod\t_\t_
    4\teseja\tesej\tNOUN\tNcmsg\t_\t2\tnmod\t_\t_
    5\t.\t.\tPUNCT\tZ\t_\t2\tpunct\t_\t_

    # sent_id = solar2.1.1
    # text = Prva poved drugega eseja.
    1\tPrva\tprv\tADJ\tAgpfsn\t_\t2\tamod\t_\t_
    2\tpoved\tpoved\tNOUN\tNcfsn\t_\t0\troot\t_\t_
    3\tdrugega\tdrug\tADJ\tAgpmsg\t_\t4\tamod\t_\t_
    4\teseja\tesej\tNOUN\tNcmsg\t_\t2\tnmod\t_\t_
    5\t.\t.\tPUNCT\tZ\t_\t2\tpunct\t_\t_
""")

NER_SENTENCE = textwrap.dedent("""\
    # sent_id = ner.s1
    # text = Janez Novak je iz Ljubljane.
    1\tJanez\tJanez\tPROPN\tNpmsn\tCase=Nom|Gender=Masc|Number=Sing\t3\tnsubj\t_\tNER=B-PER
    2\tNovak\tNovak\tPROPN\tNpmsn\tCase=Nom|Gender=Masc|Number=Sing\t1\tflat\t_\tNER=I-PER
    3\tje\tbiti\tAUX\tVa-r3s-n\tMood=Ind|Number=Sing|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin\t0\troot\t_\tNER=O
    4\tiz\tiz\tADP\tSg\tCase=Gen\t3\tobl\t_\tNER=O
    5\tLjubljane\tLjubljana\tPROPN\tNpfsg\tCase=Gen|Gender=Fem|Number=Sing\t4\tnmod\t_\tNER=B-LOC
    6\t.\t.\tPUNCT\tZ\t_\t3\tpunct\t_\tNER=O
""")

UNDERSCORE_SENTENCE = textwrap.dedent("""\
    # sent_id = under.s1
    # text = Primer.
    1\tPrimer\tprimer\tNOUN\t_\t_\t0\troot\t_\t_
    2\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_
""")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _write_conllu(tmp_path: Path, filename: str, content: str) -> Path:
    """Write *content* to *tmp_path / filename* and return the path.

    Args:
        tmp_path (Path): Temporary directory provided by pytest.
        filename (str): File name to create.
        content (str): CoNLL-U content to write.

    Returns:
        Path: Path to the written file.
    """
    p = tmp_path / filename
    p.write_text(content, encoding="utf-8")
    return p


def _extract(tmp_path: Path, content: str, filename: str = "test.conllu") -> List[Document]:
    """Write content to a .conllu file and extract documents.

    Args:
        tmp_path (Path): Temporary directory.
        content (str): CoNLL-U content.
        filename (str): Name of the .conllu file to write (drives the
            per-file-fallback doc_id when no `# newdoc id` markers
            appear in the content).

    Returns:
        List[Document]: Extracted documents.
    """
    _write_conllu(tmp_path, filename, content)
    extractor = ConlluExtractor()
    return list(extractor.extract(tmp_path, source="test", domain="news"))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestConlluExtractor:
    """Tests for ConlluExtractor."""

    def test_one_newdoc_two_sentences_yields_single_document(self, tmp_path: Path) -> None:
        """Sentences sharing one `# newdoc id` collapse to one Document."""
        docs = _extract(tmp_path, ONE_NEWDOC_TWO_SENTENCES)
        assert len(docs) == 1
        # Text is the two sentence strings joined by a sentence-boundary
        # newline so datatrove's sentence splitter retains the cue.
        assert docs[0].text == ("Predsednik je odprl sejo.\nSeja se je začela ob devetih.")

    def test_one_newdoc_flat_tokens_across_sentences(self, tmp_path: Path) -> None:
        """Annotations.tokens concatenates tokens from every sentence."""
        docs = _extract(tmp_path, ONE_NEWDOC_TWO_SENTENCES)
        tokens = docs[0].annotations.tokens  # type: ignore[union-attr]
        # 5 tokens from sentence 1 + 7 from sentence 2.
        assert len(tokens) == 12
        assert tokens[0].form == "Predsednik"
        assert tokens[0].upos == "NOUN"
        # First token of sentence 2 sits at flat index 5.
        assert tokens[5].form == "Seja"
        assert tokens[5].upos == "NOUN"

    def test_one_newdoc_sentence_spans(self, tmp_path: Path) -> None:
        """Annotations.sentences carries one [start, end] per sentence."""
        docs = _extract(tmp_path, ONE_NEWDOC_TWO_SENTENCES)
        ann = docs[0].annotations
        assert ann is not None
        assert ann.sentences == [[0, 4], [5, 11]]

    def test_doc_id_from_newdoc_marker(self, tmp_path: Path) -> None:
        """doc_id comes from `# newdoc id`, not per-sentence `# sent_id`."""
        docs = _extract(tmp_path, ONE_NEWDOC_TWO_SENTENCES)
        assert docs[0].doc_id == "doc1"

    def test_two_newdocs_yield_two_documents(self, tmp_path: Path) -> None:
        """Each `# newdoc id` marker starts a fresh Document."""
        docs = _extract(tmp_path, TWO_NEWDOCS)
        assert len(docs) == 2
        assert docs[0].doc_id == "doc1"
        assert docs[1].doc_id == "doc2"
        # Each document carries only its own sentences.
        assert docs[0].annotations.sentences == [[0, 4]]  # type: ignore[union-attr]
        assert docs[1].annotations.sentences == [[0, 6]]  # type: ignore[union-attr]
        assert docs[0].text == "Predsednik je odprl sejo."
        assert docs[1].text == "Seja se je začela ob devetih."

    def test_per_file_fallback_when_no_newdoc(self, tmp_path: Path) -> None:
        """No newdoc and flat sent_ids collapse to one Document per file."""
        docs = _extract(tmp_path, NO_NEWDOC_MARKER, filename="essay.conllu")
        assert len(docs) == 1
        assert docs[0].doc_id == "essay"
        ann = docs[0].annotations
        assert ann is not None
        # Both sentences end up in the one Document.
        assert ann.sentences == [[0, 2], [3, 5]]
        assert docs[0].text == "Prva poved.\nDruga poved."

    def test_sent_id_prefix_splits_solar_style_essays(self, tmp_path: Path) -> None:
        """No newdoc + hierarchical sent_ids → split by leading prefix."""
        docs = _extract(tmp_path, SOLAR_STYLE_TWO_ESSAYS, filename="solar-orig.conllu")
        assert len(docs) == 2
        # The prefix becomes the doc_id, surfacing the source's own
        # document identifier instead of the file stem.
        assert docs[0].doc_id == "solar1"
        assert docs[1].doc_id == "solar2"
        # Essay 1 has 2 sentences (5 + 5 tokens), essay 2 has 1
        # (5 tokens).
        ann0 = docs[0].annotations
        ann1 = docs[1].annotations
        assert ann0 is not None and ann1 is not None
        assert ann0.sentences == [[0, 4], [5, 9]]
        assert ann1.sentences == [[0, 4]]
        assert docs[0].text == ("Prva poved prvega eseja.\nDruga poved prvega eseja.")
        assert docs[1].text == "Prva poved drugega eseja."

    def test_newdoc_marker_overrides_sent_id_prefix_heuristic(self, tmp_path: Path) -> None:
        """A `# newdoc id` marker disables the prefix heuristic.

        When both signals are present, `# newdoc id` takes priority;
        subsequent sent_id prefix changes within the same newdoc are
        ignored (the source has explicitly declared the boundaries).
        """
        # Two newdocs, but the sent_ids' leading components vary
        # within each newdoc — those variations must NOT split docs.
        content = textwrap.dedent("""\
            # newdoc id = paper1
            # sent_id = chapter1.s1
            # text = Prvo.
            1\tPrvo\tprv\tADJ\t_\t_\t0\troot\t_\t_
            2\t.\t.\tPUNCT\tZ\t_\t1\tpunct\t_\t_

            # sent_id = chapter2.s1
            # text = Drugo.
            1\tDrugo\tdrug\tADJ\t_\t_\t0\troot\t_\t_
            2\t.\t.\tPUNCT\tZ\t_\t1\tpunct\t_\t_

            # newdoc id = paper2
            # sent_id = chapter1.s1
            # text = Tretje.
            1\tTretje\ttretji\tADJ\t_\t_\t0\troot\t_\t_
            2\t.\t.\tPUNCT\tZ\t_\t1\tpunct\t_\t_
        """)
        docs = _extract(tmp_path, content)
        assert len(docs) == 2
        assert docs[0].doc_id == "paper1"
        assert docs[1].doc_id == "paper2"

    def test_source_and_domain(self, tmp_path: Path) -> None:
        """Source and domain are passed through to each Document."""
        _write_conllu(tmp_path, "a.conllu", SENTENCE_1)
        extractor = ConlluExtractor()
        docs = list(extractor.extract(tmp_path, source="ssj500k", domain="news"))
        assert docs[0].source == "ssj500k"
        assert docs[0].domain == "news"

    def test_processes_multiple_files(self, tmp_path: Path) -> None:
        """Both .conllu and .conll files are discovered and processed."""
        _write_conllu(tmp_path, "file1.conllu", SENTENCE_1)
        # SENTENCE_2 has no newdoc id but its `# sent_id = doc1.s2`
        # has a hierarchical prefix — the sent_id-prefix heuristic
        # surfaces "doc1" as the doc_id.
        _write_conllu(tmp_path, "file2.conll", SENTENCE_2)
        extractor = ConlluExtractor()
        docs = list(extractor.extract(tmp_path, source="test", domain="test"))
        assert len(docs) == 2
        assert docs[0].doc_id == "doc1"  # from `# newdoc id` in SENTENCE_1
        assert docs[1].doc_id == "doc1"  # from sent_id prefix in SENTENCE_2

    def test_handles_underscore_feats(self, tmp_path: Path) -> None:
        """_ in feats column is converted to None."""
        docs = _extract(tmp_path, UNDERSCORE_SENTENCE)
        tokens = docs[0].annotations.tokens  # type: ignore[union-attr]
        assert tokens[0].feats is None

    def test_text_reconstructed_when_comment_absent(self, tmp_path: Path) -> None:
        """Text is rebuilt from token forms when # text is absent."""
        content = textwrap.dedent("""\
            # sent_id = x.s1
            1\tLepa\tlep\tADJ\t_\t_\t2\tamod\t_\t_
            2\tbeseda\tbeseda\tNOUN\t_\t_\t0\troot\t_\tSpaceAfter=No
            3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_
        """)
        docs = _extract(tmp_path, content)
        assert len(docs) == 1
        # Per-file fallback yields one Document whose text is the single
        # reconstructed sentence — no trailing newline because there is
        # only one sentence to join.
        assert docs[0].text == "Lepa beseda."

    def test_space_after_no_sets_token_flag(self, tmp_path: Path) -> None:
        """SpaceAfter=No in MISC → space_after=False on that token only."""
        content = textwrap.dedent("""\
            # sent_id = x.s1
            1\tLepa\tlep\tADJ\t_\t_\t2\tamod\t_\t_
            2\tbeseda\tbeseda\tNOUN\t_\t_\t0\troot\t_\tSpaceAfter=No
            3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_
        """)
        docs = _extract(tmp_path, content)
        tokens = docs[0].annotations.tokens  # type: ignore[union-attr]
        assert [t.space_after for t in tokens] == [True, False, True]
        # Text and space_after derive from the same MISC signal.
        assert docs[0].text == "Lepa beseda."

    def test_space_after_true_when_misc_absent(self, tmp_path: Path) -> None:
        """No SpaceAfter=No anywhere → all tokens keep space_after=True."""
        docs = _extract(tmp_path, SENTENCE_1)
        tokens = docs[0].annotations.tokens  # type: ignore[union-attr]
        assert all(t.space_after for t in tokens)

    def test_space_after_detected_among_other_misc(self, tmp_path: Path) -> None:
        """SpaceAfter=No is found inside a multi-valued MISC field."""
        content = textwrap.dedent("""\
            # sent_id = x.s1
            1\tLepa\tlep\tADJ\t_\t_\t2\tamod\t_\tNER=O|SpaceAfter=No
            2\tbeseda\tbeseda\tNOUN\t_\t_\t0\troot\t_\tNER=O
        """)
        docs = _extract(tmp_path, content)
        tokens = docs[0].annotations.tokens  # type: ignore[union-attr]
        assert [t.space_after for t in tokens] == [False, True]
        assert docs[0].text == "Lepabeseda"

    def test_directory_named_like_conll_is_skipped(self, tmp_path: Path) -> None:
        """Glob must not return directories whose name ends in .conll."""
        (tmp_path / "KZB.conll").mkdir()
        _write_conllu(tmp_path / "KZB.conll", "inner.conllu", SENTENCE_1)
        extractor = ConlluExtractor()
        docs = list(extractor.extract(tmp_path, source="kzb", domain="x"))
        # Should find the .conllu inside the directory and not crash.
        assert len(docs) == 1

    def test_registered_as_conllu(self) -> None:
        """ConlluExtractor is registered under the 'conllu' key."""
        from slm4ie.data.extract.extractors import get_extractor

        extractor = get_extractor("conllu")
        assert isinstance(extractor, ConlluExtractor)


class TestConlluMetadata:
    """End-to-end metadata injection from an external TSV."""

    def test_metadata_attached_to_every_doc_in_file(self, tmp_path: Path) -> None:
        """Every Document from a file shares the file's per-doc metadata.

        Uses the two-newdoc fixture so the file yields two Documents
        — both should carry the same metadata since sidecar TSV rows
        are keyed by filename, not by `# newdoc id`.
        """
        _write_conllu(tmp_path, "kzb-001.conllu", TWO_NEWDOCS)
        tsv = tmp_path / "meta.tsv"
        tsv.write_text(
            "ID\tFields\tType\nkzb-001\tgeografija,zgodovina\tmonografija\n",
            encoding="utf-8",
        )

        extractor = ConlluExtractor()
        docs = list(
            extractor.extract(
                tmp_path,
                source="kzb",
                domain="scientific",
                metadata={
                    "path": "meta.tsv",
                    "key_column": "ID",
                    "fields": {"Fields": "field", "Type": "doctype"},
                    "splits": {"Fields": ","},
                },
            )
        )

        assert len(docs) == 2
        expected = {"field": ["geografija", "zgodovina"], "doctype": "monografija"}
        assert docs[0].metadata == expected
        assert docs[1].metadata == expected

    def test_regex_key_pattern_extracts_id(self, tmp_path: Path) -> None:
        """key_pattern lets the OSS numeric ID drive the lookup."""
        _write_conllu(tmp_path, "oss-42.conllu", SENTENCE_1)
        tsv = tmp_path / "meta.tsv"
        tsv.write_text("id\tudc\n42\t502\n", encoding="utf-8")

        extractor = ConlluExtractor()
        docs = list(
            extractor.extract(
                tmp_path,
                source="oss",
                domain="scientific",
                metadata={
                    "path": "meta.tsv",
                    "key_column": "id",
                    "key_pattern": r"^oss-(\d+)$",
                    "fields": {"udc": "udc"},
                },
            )
        )

        assert docs[0].metadata == {"udc": "502"}

    def test_no_metadata_kwarg_keeps_empty_dict(self, tmp_path: Path) -> None:
        """Without the kwarg, metadata stays empty (backward compatible)."""
        docs = _extract(tmp_path, SENTENCE_1)
        assert docs[0].metadata == {}


# ---------------------------------------------------------------------------
# Entity spans
# ---------------------------------------------------------------------------

# Two sentences under one newdoc, raw lower-case ssj500k/SUK labels:
# a multi-token entity, an `I-` continuation, a `deriv-per` label, an
# entity glued to punctuation via SpaceAfter=No, and an `O`-only sentence.
ENTITY_DOC = textwrap.dedent("""\
    # newdoc id = ent1
    # sent_id = ent1.s1
    # text = Vlada je razpravljala.
    1\tVlada\tvlada\tNOUN\tNcfsn\t_\t3\tnsubj\t_\tNER=O
    2\tje\tbiti\tAUX\tVa-r3s-n\t_\t3\taux\t_\tNER=O
    3\trazpravljala\trazpravljati\tVERB\tVmpp-sf\t_\t0\troot\t_\tNER=O
    4\t.\t.\tPUNCT\tZ\t_\t3\tpunct\t_\tNER=O

    # sent_id = ent1.s2
    # text = Janez Novak iz Nove Gorice pozna Freudovo delo (Evropa).
    1\tJanez\tJanez\tPROPN\tNpmsn\t_\t6\tnsubj\t_\tNER=B-per
    2\tNovak\tNovak\tPROPN\tNpmsn\t_\t1\tflat\t_\tNER=I-per
    3\tiz\tiz\tADP\tSg\t_\t4\tcase\t_\tNER=O
    4\tNove\tnov\tADJ\tAgpfsg\t_\t6\tobl\t_\tNER=B-loc
    5\tGorice\tGorica\tPROPN\tNpfsg\t_\t4\tflat\t_\tNER=I-loc
    6\tpozna\tpoznati\tVERB\tVmpr3s\t_\t0\troot\t_\tNER=O
    7\tFreudovo\tFreudov\tADJ\tAspfsa\t_\t8\tamod\t_\tNER=B-deriv-per
    8\tdelo\tdelo\tNOUN\tNcnsa\t_\t6\tobj\t_\tNER=O
    9\t(\t(\tPUNCT\tZ\t_\t10\tpunct\tSpaceAfter=No\tNER=O
    10\tEvropa\tEvropa\tPROPN\tNpfsn\t_\t8\tappos\tSpaceAfter=No\tNER=B-loc
    11\t)\t)\tPUNCT\tZ\t_\t10\tpunct\tSpaceAfter=No\tNER=O
    12\t.\t.\tPUNCT\tZ\t_\t6\tpunct\t_\tNER=O
""")

# A stray `I-` with no open span opens one; an `I-` with another label
# closes the open span and opens a new one.
STRAY_I_DOC = textwrap.dedent("""\
    # newdoc id = stray
    # sent_id = stray.s1
    # text = Novak Ljubljana Pariz
    1\tNovak\tNovak\tPROPN\tNpmsn\t_\t0\troot\t_\tNER=I-per
    2\tLjubljana\tLjubljana\tPROPN\tNpfsn\t_\t1\tflat\t_\tNER=B-loc
    3\tPariz\tPariz\tPROPN\tNpmsn\t_\t1\tflat\t_\tNER=I-org
""")

# The `# text` comment disagrees with the tokens, so alignment fails.
MISALIGNED_DOC = textwrap.dedent("""\
    # newdoc id = bad
    # sent_id = bad.s1
    # text = Nekaj povsem drugega.
    1\tJanez\tJanez\tPROPN\tNpmsn\t_\t0\troot\t_\tNER=B-per
    2\t.\t.\tPUNCT\tZ\t_\t1\tpunct\t_\tNER=O
""")


def _surfaces(doc: Document) -> List[tuple]:
    """Return `(surface, label)` for every span of *doc*.

    Args:
        doc (Document): An extracted document with entity spans.

    Returns:
        List[tuple]: `(text[start:end], label)` per span, in order.
    """
    assert doc.annotations is not None and doc.annotations.spans is not None
    return [(doc.text[s:e], label) for s, e, label in doc.annotations.spans]


# A multiword token ("naujo" = "ne bojo", Janes-Tag style) whose words do not
# occur in the text, followed by an entity, and an entity inside a multiword token.
MULTIWORD_DOC = textwrap.dedent("""\
    # newdoc id = mwt
    # sent_id = mwt.s1
    # text = Da se naujozdaj na Planico.
    1\tDa\tda\tSCONJ\tCs\t_\t_\t_\t_\tNER=O
    2\tse\tse\tPRON\tPx\t_\t_\t_\t_\tNER=O
    3-4\tnaujo\t_\t_\t_\t_\t_\t_\t_\tNER=O|SpaceAfter=No
    3\tne\tne\tPART\tQ\t_\t_\t_\t_\tNER=O
    4\tbojo\tbiti\tAUX\tVa\t_\t_\t_\t_\tNER=O
    5\tzdaj\tzdaj\tADV\tRgp\t_\t_\t_\t_\tNER=O
    6\tna\tna\tADP\tSa\t_\t_\t_\t_\tNER=O
    7\tPlanico\tPlanica\tPROPN\tNpfsa\t_\t_\t_\t_\tNER=B-loc|SpaceAfter=No
    8\t.\t.\tPUNCT\tZ\t_\t_\t_\t_\tNER=O

    # sent_id = mwt.s2
    # text = Vprašal sem ga.
    1-2\tVprašal\t_\t_\t_\t_\t_\t_\t_\tNER=O
    1\tVpraša\tvprašati\tVERB\tVm\t_\t_\t_\t_\tNER=B-per
    2\tl\tl\tAUX\tVa\t_\t_\t_\t_\tNER=I-per
    3\tsem\tbiti\tAUX\tVa\t_\t_\t_\t_\tNER=O
    4\tga\ton\tPRON\tPp\t_\t_\t_\t_\tNER=O|SpaceAfter=No
    5\t.\t.\tPUNCT\tZ\t_\t_\t_\t_\tNER=O
""")


class TestEntitySpans:
    """Entity spans decoded from `NER=` MISC tags."""

    def test_spans_match_surface_text(self, tmp_path: Path) -> None:
        """Every span slices its entity's surface string out of the document text."""
        (doc,) = _extract(tmp_path, ENTITY_DOC)
        assert _surfaces(doc) == [
            ("Janez Novak", "PER"),
            ("Nove Gorice", "LOC"),
            ("Freudovo", "DERIV-PER"),
            ("Evropa", "LOC"),
        ]

    def test_second_sentence_offsets_are_shifted(self, tmp_path: Path) -> None:
        """Offsets are relative to the newline-joined document text, not the sentence."""
        (doc,) = _extract(tmp_path, ENTITY_DOC)
        first = doc.annotations.spans[0]
        assert first[0] == len("Vlada je razpravljala.") + 1

    def test_entity_free_annotated_doc_has_empty_list(self, tmp_path: Path) -> None:
        """A document whose tokens carry only `O` tags gets `spans == []`."""
        (doc,) = _extract(tmp_path, SENTENCE_1)
        assert doc.annotations.spans == []

    def test_source_without_ner_tags_has_no_spans(self, tmp_path: Path) -> None:
        """A source without the `NER=` attribute leaves `spans` unset."""
        (doc,) = _extract(tmp_path, NO_NEWDOC_MARKER)
        assert doc.annotations.spans is None

    def test_stray_continuation_opens_span(self, tmp_path: Path) -> None:
        """Lenient IOB: a stray `I-` opens a span, a label change closes it."""
        (doc,) = _extract(tmp_path, STRAY_I_DOC)
        assert _surfaces(doc) == [("Novak", "PER"), ("Ljubljana", "LOC"), ("Pariz", "ORG")]

    def test_reconstructed_text_aligns(self, tmp_path: Path) -> None:
        """Without a `# text` comment the rendered text aligns by construction."""
        content = "\n".join(line for line in ENTITY_DOC.splitlines() if not line.startswith("# text")) + "\n"
        (doc,) = _extract(tmp_path, content)
        assert [s for s, _ in _surfaces(doc)] == ["Janez Novak", "Nove Gorice", "Freudovo", "Evropa"]

    def test_misaligned_sentence_yields_no_spans_and_warns(self, tmp_path: Path, caplog) -> None:
        """A sentence whose tokens cannot be aligned contributes no spans and is counted."""
        with caplog.at_level("WARNING"):
            (doc,) = _extract(tmp_path, MISALIGNED_DOC)
        assert doc.annotations.spans == []
        assert any("1 sentence" in rec.message for rec in caplog.records)

    def test_multiword_token_aligns_on_its_surface_form(self, tmp_path: Path) -> None:
        """Words of a multiword token take its surface range, so later spans are kept."""
        (doc,) = _extract(tmp_path, MULTIWORD_DOC)
        assert _surfaces(doc) == [("Planico", "LOC"), ("Vprašal", "PER")]

    def test_multiword_token_without_text_comment_keeps_spans(self, tmp_path: Path) -> None:
        """Without `# text` the words render the text, so spans after a multiword token survive."""
        content = "\n".join(line for line in MULTIWORD_DOC.splitlines() if not line.startswith("# text")) + "\n"
        (doc,) = _extract(tmp_path, content)
        assert [label for _, label in _surfaces(doc)] == ["LOC", "PER"]


class TestSentenceDocuments:
    """A document listed in `sentence_documents` yields one Document per sentence."""

    def test_listed_document_splits_into_sentences_keyed_by_sent_id(self, tmp_path: Path) -> None:
        """Each sentence becomes its own document, its spans shifted to the sentence."""
        _write_conllu(tmp_path, "test.conllu", ENTITY_DOC)

        docs = list(ConlluExtractor().extract(tmp_path, "test", "news", metadata={"sentence_documents": ["ent1"]}))

        assert [d.doc_id for d in docs] == ["ent1.s1", "ent1.s2"]
        assert docs[0].annotations.spans == []
        assert _surfaces(docs[1])[0] == ("Janez Novak", "PER")

    def test_unlisted_document_stays_whole(self, tmp_path: Path) -> None:
        """A document not in the list keeps all its sentences."""
        _write_conllu(tmp_path, "test.conllu", ENTITY_DOC)

        docs = list(ConlluExtractor().extract(tmp_path, "test", "news", metadata={"sentence_documents": ["other"]}))

        assert [d.doc_id for d in docs] == ["ent1"]
