"""Tests for slm4ie/tokenizers/metrics.py with hand-checked values."""

import random
from typing import Any, Callable, Dict, List, Tuple

import pytest

from slm4ie.tokenizers import metrics
from slm4ie.tokenizers.morphology import MorphemeSegmentation, MorphLexicon, _add_to_lexicon

pytestmark = pytest.mark.dependency_groups()


def _call_with_timeout(func: Callable[[], Any], timeout: float) -> Any:
    """Run `func` in a thread and fail if it does not finish in `timeout`.

    Used to turn a non-terminating call into a test failure rather than a hung
    suite, so a regression that reintroduces an unbounded loop is caught.

    Args:
        func (Callable[[], Any]): Zero-argument callable to run.
        timeout (float): Seconds to wait before declaring failure.

    Returns:
        Any: The callable's return value.
    """
    import threading

    box: Dict[str, Any] = {}

    def _run() -> None:
        box["result"] = func()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        pytest.fail(f"call did not terminate within {timeout}s (unbounded loop?)")
    return box["result"]


class _FakeTokenizer:
    """A tokenizer whose segmentation is fixed by a lookup table."""

    name = "fake"

    def __init__(self, table: Dict[str, List[str]]):
        """Store the per-word piece table.

        Args:
            table (Dict[str, List[str]]): Word to its fixed pieces; words not
                present fall back to characters.
        """
        self._table = table

    def encode(self, text: str) -> List[str]:
        """Return the fixed pieces for `text`, else its characters."""
        return self._table.get(text, list(text))

    def encode_ids(self, text: str) -> List[int]:
        """Return positional ids for the pieces of `text`."""
        return list(range(len(self.encode(text))))

    def encode_offsets(self, text: str) -> List[Tuple[str, int, int]]:
        """Return each fixed piece with its character span in `text`."""
        spans: List[Tuple[str, int, int]] = []
        cursor = 0
        for piece in self.encode(text):
            spans.append((piece, cursor, cursor + len(piece)))
            cursor += len(piece)
        return spans

    @property
    def vocab(self) -> Dict[str, int]:
        """Return an empty vocabulary (unused by these tests)."""
        return {}


def _lexicon(entries) -> MorphLexicon:
    """Build a lexicon from `(form, morphemes)` pairs.

    Args:
        entries: Iterable of `(form, morphemes)` tuples.

    Returns:
        MorphLexicon: The populated lexicon.
    """
    lexicon = MorphLexicon()
    for form, morphemes in entries:
        labels = ["stem"] + ["suffix"] * (len(morphemes) - 1)
        _add_to_lexicon(lexicon, MorphemeSegmentation(form, list(morphemes), labels, form))
    return lexicon


class TestRenyi:
    """Tests for Renyi entropy and efficiency."""

    def test_uniform_efficiency_is_one(self):
        """A uniform distribution has Renyi efficiency 1."""
        freqs = {"a": 1, "b": 1, "c": 1, "d": 1}
        assert abs(metrics.renyi_efficiency(freqs, alpha=2.5) - 1.0) < 1e-9

    def test_single_type_efficiency_is_zero(self):
        """A single token type yields efficiency 0."""
        assert metrics.renyi_efficiency({"a": 5}) == 0.0

    def test_skewed_below_uniform(self):
        """A skewed distribution scores below 1."""
        assert metrics.renyi_efficiency({"a": 97, "b": 1, "c": 1, "d": 1}, alpha=2.5) < 1.0


class TestCompressionAndFertility:
    """Tests for the compression and fertility helpers."""

    def test_fertility(self):
        """Fertility is tokens divided by words."""
        assert metrics.fertility(10, 4) == 2.5
        assert metrics.fertility(0, 0) == 0.0

    def test_compression_stats(self):
        """Compression stats compute the expected ratios."""
        stats = metrics.compression_stats(n_tokens=4, n_chars=8, n_bytes=8)
        assert stats["ctc_total"] == 4.0
        assert stats["chars_per_token"] == 2.0
        assert stats["tokens_per_byte"] == 0.5

    def test_corpus_token_stats_single_pass(self):
        """corpus_token_stats accumulates pieces, words, chars, and bytes."""
        tok = _FakeTokenizer({"hiša": ["hiš", "a"], "pes": ["pes"]})
        stats = metrics.corpus_token_stats(tok, ["hiša", "pes"])
        assert stats["n_tokens"] == 3
        assert stats["n_words"] == 2
        assert stats["n_chars"] == len("hiša") + len("pes")


class TestMorphScore:
    """Tests for boundary-based MorphScore."""

    def test_perfect_match_f1_one(self):
        """Matching the gold boundaries exactly gives F1 = 1."""
        lex = _lexicon([("hiše", ["hiš", "e"]), ("hiši", ["hiš", "i"])])
        tok = _FakeTokenizer({"hiše": ["hiš", "e"], "hiši": ["hiš", "i"]})
        result = metrics.morph_score(tok, lex)
        assert result["f1"] == 1.0
        assert result["coverage"] == 1.0

    def test_oversplit_lowers_precision(self):
        """Splitting a monomorphemic word adds a false-positive boundary."""
        lex = _lexicon([("hiše", ["hiš", "e"]), ("hiša", ["hiša"])])
        tok = _FakeTokenizer({"hiše": ["hiš", "e"], "hiša": ["hi", "ša"]})
        result = metrics.morph_score(tok, lex)
        assert result["precision"] < 1.0


class TestMorphEditDistance:
    """Tests for the morpheme edit-distance score."""

    def test_exact_match_is_zero(self):
        """Segments equal to gold morphemes give edit distance 0 (best)."""
        lex = _lexicon([("hiše", ["hiš", "e"])])
        tok = _FakeTokenizer({"hiše": ["hiš", "e"]})
        assert metrics.morph_edit_distance(tok, lex) == 0.0

    def test_mismatch_above_zero(self):
        """A different segmentation gives a positive raw distance."""
        lex = _lexicon([("hiše", ["hiš", "e"])])
        tok = _FakeTokenizer({"hiše": ["h", "i", "š", "e"]})
        assert metrics.morph_edit_distance(tok, lex) > 0.0


class TestMorphConsistency:
    """Tests for the morpheme/token consistency F1."""

    _LEX = [("hiše", ["hiš", "e"]), ("hiši", ["hiš", "i"]), ("pesa", ["pes", "a"]), ("pesu", ["pes", "u"])]

    def test_consistent_scores_one(self):
        """Morpheme-sharing words sharing a token yield F1 = 1."""
        lex = _lexicon(self._LEX)
        tok = _FakeTokenizer({"hiše": ["hiš", "e"], "hiši": ["hiš", "i"], "pesa": ["pes", "a"], "pesu": ["pes", "u"]})
        assert metrics.morph_consistency_score(tok, lex) == 1.0

    def test_inconsistent_scores_below_one(self):
        """When a stem is split differently across forms, F1 drops below 1."""
        lex = _lexicon(self._LEX)
        # 'hiše' splits the 'hiš' stem differently, so hiše/hiši share no token.
        tok = _FakeTokenizer({"hiše": ["hi", "še"], "hiši": ["hiš", "i"], "pesa": ["pes", "a"], "pesu": ["pes", "u"]})
        assert metrics.morph_consistency_score(tok, lex) < 1.0


class TestGroupedPairs:
    """Tests for the per-group pair sampler underpinning morph consistency."""

    def test_terminates_when_later_group_is_starved(self):
        """A starved oversized group must not spin forever.

        Two identical 3-member groups with a cap of 2: the first contributes 2
        of the 3 possible pairs, so under a global-dedup rejection loop the
        second group can only ever find 1 fresh pair while needing 2, and loops
        forever. Per-group sampling bounds each group independently, so the call
        terminates.
        """
        index = {"k1": ["a", "b", "c"], "k2": ["a", "b", "c"]}
        result = _call_with_timeout(lambda: metrics._grouped_pairs(index, 2, random.Random(0)), timeout=10.0)
        all_pairs = {("a", "b"), ("a", "c"), ("b", "c")}
        assert result, "expected at least one sampled pair"
        assert result <= all_pairs

    def test_small_group_enumerated_fully(self):
        """A group whose total pairs fit the cap is enumerated exactly."""
        result = metrics._grouped_pairs({"k": ["a", "b", "c"]}, 5, random.Random(0))
        assert result == {("a", "b"), ("a", "c"), ("b", "c")}

    def test_large_group_capped_per_group(self):
        """An oversized group contributes exactly the cap of distinct pairs."""
        members = [f"f{i}" for i in range(50)]  # 1225 possible pairs, cap below it
        result = metrics._grouped_pairs({"k": members}, 10, random.Random(0))
        assert len(result) == 10
        assert len({tuple(sorted(p)) for p in result}) == 10

    def test_deterministic_under_same_seed(self):
        """The same seed yields the same sampled pair set."""
        members = [f"f{i}" for i in range(40)]
        a = metrics._grouped_pairs({"k": members}, 8, random.Random(7))
        b = metrics._grouped_pairs({"k": members}, 8, random.Random(7))
        assert a == b


class _GappyTokenizer(_FakeTokenizer):
    """A tokenizer whose spans skip the first character of every form."""

    def encode_offsets(self, text: str) -> List[Tuple[str, int, int]]:
        """Return one span that leaves the first character uncovered."""
        return [(text[1:], 1, len(text))]


def _segmentation(form: str, morphemes: List[str]) -> MorphemeSegmentation:
    """Build a stem-ending segmentation, the ending being the second morpheme if any.

    Args:
        form (str): The surface form.
        morphemes (List[str]): The stem, then the ending when there is one.

    Returns:
        MorphemeSegmentation: The gold cut of `form`.
    """
    labels = ["stem"] + ["suffix"] * (len(morphemes) - 1)
    return MorphemeSegmentation(form, morphemes, labels, morphemes[0])


def _part_stats(table: Dict[str, List[str]], gold: List[Tuple[str, List[str]]]) -> Dict[str, list]:
    """Score `gold` with a fake tokenizer built from `table`.

    Args:
        table (Dict[str, List[str]]): Word to its fixed pieces.
        gold (List[Tuple[str, List[str]]]): `(form, morphemes)` pairs.

    Returns:
        Dict[str, list]: The per-form stats of `morph_part_stats`.
    """
    return metrics.morph_part_stats(_FakeTokenizer(table), [_segmentation(f, m) for f, m in gold])


class TestStemIntegrity:
    """Tests for stem integrity, read from `morph_part_stats`."""

    def test_intact_stem_with_boundary_at_its_end_scores_one(self):
        """A stem kept whole and cut off from its ending scores 1."""
        stats = _part_stats({"hiše": ["hiš", "e"]}, [("hiše", ["hiš", "e"])])
        assert stats["stem_intact"] == [1]

    def test_one_token_form_with_ending_scores_zero(self):
        """A form kept as one token has no boundary at the stem's end."""
        stats = _part_stats({"hiše": ["hiše"]}, [("hiše", ["hiš", "e"])])
        assert stats["stem_intact"] == [0]

    def test_form_without_ending_needs_no_end_boundary(self):
        """A bare stem kept as one token scores 1; cut inside, it scores 0."""
        stats = _part_stats({"pes": ["pes"], "miš": ["mi", "š"]}, [("pes", ["pes"]), ("miš", ["miš"])])
        assert stats["stem_intact"] == [1, 0]


class TestEndingIntegrity:
    """Tests for ending integrity, read from `morph_part_stats`."""

    def test_ending_starting_at_a_boundary_scores_one(self):
        """An ending that is its own token scores 1."""
        stats = _part_stats({"hiše": ["hiš", "e"]}, [("hiše", ["hiš", "e"])])
        assert stats["ending_intact"] == [1]

    def test_token_straddling_stem_and_ending_scores_zero(self):
        """A token holding the stem's end and the ending's start scores 0."""
        stats = _part_stats({"hiše": ["hi", "še"]}, [("hiše", ["hiš", "e"])])
        assert stats["ending_intact"] == [0]

    def test_boundary_inside_the_ending_scores_zero(self):
        """An ending cut into two tokens scores 0."""
        stats = _part_stats({"hišama": ["hiš", "am", "a"]}, [("hišama", ["hiš", "ama"])])
        assert stats["ending_intact"] == [0]

    def test_form_without_ending_is_skipped(self):
        """A form with no ending carries the skip marker -1."""
        stats = _part_stats({"pes": ["pes"]}, [("pes", ["pes"])])
        assert stats["ending_intact"] == [-1]


class TestParadigmConsistency:
    """Tests for paradigm consistency over a lexeme's stem cuts."""

    def test_shared_stem_tuple_scores_one(self):
        """Forms whose stems are cut alike score 1."""
        stats = _part_stats(
            {"hiše": ["hiš", "e"], "hiši": ["hiš", "i"]}, [("hiše", ["hiš", "e"]), ("hiši", ["hiš", "i"])]
        )
        assert metrics.paradigm_consistency(stats["stem_cut"]) == 1.0

    def test_straddling_token_changes_the_tuple(self):
        """A token straddling stem and ending makes a form's stem cut differ: the modal share remains."""
        table = {"hiše": ["hi", "še"], "hiši": ["hiš", "i"], "hiša": ["hiš", "a"]}
        gold = [("hiše", ["hiš", "e"]), ("hiši", ["hiš", "i"]), ("hiša", ["hiš", "a"])]
        stats = _part_stats(table, gold)
        assert stats["stem_cut"][0] == ("hi", "še")
        assert metrics.paradigm_consistency(stats["stem_cut"]) == pytest.approx(2 / 3)

    def test_lexeme_with_one_form_is_skipped(self):
        """A lexeme with a single scored form has no consistency."""
        assert metrics.paradigm_consistency([("hiš",)]) is None


class TestTokensPerForm:
    """Tests for the token count of `morph_part_stats`."""

    def test_counts_the_tokens_of_a_form(self):
        """The token count is the number of pieces."""
        stats = _part_stats({"hišama": ["hiš", "am", "a"]}, [("hišama", ["hiš", "ama"])])
        assert stats["n_tokens"] == [3]
        assert stats["valid"] == [1]

    def test_form_without_tiling_spans_is_skipped_and_counted(self):
        """A form the spans do not tile is marked invalid and scores nothing."""
        stats = metrics.morph_part_stats(_GappyTokenizer({}), [_segmentation("hiše", ["hiš", "e"])])
        assert stats["valid"] == [0]
        assert stats["n_tokens"] == [0]
        assert stats["stem_intact"] == [-1]
        assert stats["ending_intact"] == [-1]
        assert stats["stem_cut"] == [()]


def test_rejects_a_cut_other_than_stem_and_ending():
    """A gold cut with a prefix has no single stem and ending to score."""
    segmentation = MorphemeSegmentation("pred", ["pre", "d"], ["prefix", "stem"], "pred")
    with pytest.raises(ValueError, match="pred"):
        metrics.morph_part_stats(_FakeTokenizer({}), [segmentation])
