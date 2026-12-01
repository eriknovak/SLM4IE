"""Tokenizer evaluation metrics for the Slovenian comparison.

Six metrics determine how compact and how morphologically appropriate a
tokenizer is for Slovenian. Corpus metrics (fertility, CTC compression, Renyi
efficiency) are computed over word tokens from the held-out evaluation sample.
Morphological metrics (MorphScore, Morph-Edit-Distance, Morph-Consistency) are
computed against the Sloleks-derived silver-gold lexicon and should be read as
relative comparators across tokenizers, not absolute morphological accuracy.
Stem integrity, ending integrity, paradigm consistency and tokens per form read
the same gold's stem-ending cut per form (`morph_part_stats`).

Direction of each metric (higher/lower is better) is recorded in
`METRIC_DIRECTIONS` and surfaced in the comparison report.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections import Counter as CounterType
from collections.abc import Hashable, Iterable, Sequence

from slm4ie.tokenizers.base import TokenizerSpec, split_words
from slm4ie.tokenizers.morphology import MorphemeSegmentation, MorphLexicon

# ===============================
# Defaults
# ===============================

#: Whether a higher value is better for each reported metric.
METRIC_DIRECTIONS: dict[str, str] = {
    "fertility": "lower",
    "tokens_per_byte": "lower",
    "chars_per_token": "higher",
    "renyi_efficiency": "higher",
    "morph_score_f1": "higher",
    "morph_edit_distance": "lower",
    "morph_consistency": "higher",
    "morph_score_f1_deriv": "higher",
    "morph_edit_distance_deriv": "lower",
    "morph_consistency_deriv": "higher",
    "stem_integrity": "higher",
    "ending_integrity": "higher",
    "paradigm_consistency": "higher",
    "tokens_per_form": "lower",
}

#: Marks a per-form stat that does not apply: an untiled form, or the ending of a form without one.
SKIPPED = -1


# ===============================
# Corpus metrics
# ===============================


def iter_words(text: str) -> list[str]:
    """Return the word tokens (alphabetic, no bare punctuation) of `text`.

    Args:
        text: Input text.

    Returns:
        Tokens containing at least one alphabetic character.
    """
    return [token for token in split_words(text) if any(ch.isalpha() for ch in token)]


def corpus_token_stats(tokenizer: TokenizerSpec, words: Iterable[str]) -> dict[str, object]:
    """Encode word tokens once, accumulating the stats every corpus metric needs.

    Args:
        tokenizer: The tokenizer under evaluation.
        words: Word tokens from the evaluation sample.

    Returns:
        Keys `freqs` (Counter of pieces), `n_tokens`,
            `n_words`, `n_chars`, and `n_bytes`.
    """
    freqs: CounterType[str] = Counter()
    n_tokens = 0
    n_words = 0
    n_chars = 0
    n_bytes = 0

    # encode each word and accumulate the counts
    for word in words:
        pieces = tokenizer.encode(word)
        freqs.update(pieces)
        n_tokens += len(pieces)
        n_words += 1
        n_chars += len(word)
        n_bytes += len(word.encode("utf-8"))

    return {
        "freqs": freqs,
        "n_tokens": n_tokens,
        "n_words": n_words,
        "n_chars": n_chars,
        "n_bytes": n_bytes,
    }


def corpus_doc_stats(tokenizer: TokenizerSpec, docs: Iterable[Sequence[str]]) -> dict[str, object]:
    """Encode each document once, emitting per-document sufficient statistics.

    Keeps documents grouped (rather than flattening to one word list) so the
    corpus metrics can be bootstrapped with documents as the resampling unit.
    Each returned array holds one entry per document; `freqs` aggregates the
    piece counts across the whole corpus for the Renyi point estimate.

    Args:
        tokenizer: The tokenizer under evaluation.
        docs: One word-token list per document.

    Returns:
        Keys `tokens`, `words`, `chars`, `bytes` (each a list
            of per-document totals) and `freqs` (a Counter of pieces over all
            documents).
    """
    freqs: CounterType[str] = Counter()
    tokens: list[int] = []
    words: list[int] = []
    chars: list[int] = []
    nbytes: list[int] = []

    # encode each document and record its totals
    for doc in docs:
        doc_tokens = 0
        doc_words = 0
        doc_chars = 0
        doc_bytes = 0
        for word in doc:
            pieces = tokenizer.encode(word)
            freqs.update(pieces)
            doc_tokens += len(pieces)
            doc_words += 1
            doc_chars += len(word)
            doc_bytes += len(word.encode("utf-8"))
        tokens.append(doc_tokens)
        words.append(doc_words)
        chars.append(doc_chars)
        nbytes.append(doc_bytes)

    return {"tokens": tokens, "words": words, "chars": chars, "bytes": nbytes, "freqs": freqs}


def fertility(n_tokens: int, n_words: int) -> float:
    """Return mean subword tokens per word.

    Args:
        n_tokens: Total pieces emitted over the corpus.
        n_words: Total word tokens.

    Returns:
        Tokens per word; 0.0 when there are no words. Lower is better.
    """
    return n_tokens / n_words if n_words else 0.0


def compression_stats(n_tokens: int, n_chars: int, n_bytes: int) -> dict[str, float]:
    """Return Corpus-Token-Count compression statistics.

    Args:
        n_tokens: Total pieces emitted over the corpus.
        n_chars: Total characters in the corpus words.
        n_bytes: Total UTF-8 bytes in the corpus words.

    Returns:
        `ctc_total` (raw token count, lower is better),
            `tokens_per_byte` (lower is better), and `chars_per_token`
            (higher is better).
    """
    return {
        "ctc_total": float(n_tokens),
        "tokens_per_byte": n_tokens / n_bytes if n_bytes else 0.0,
        "chars_per_token": n_chars / n_tokens if n_tokens else 0.0,
    }


def _logsumexp(values: list[float]) -> float:
    """Return log(sum(exp(values))) computed stably.

    Args:
        values: Log-domain values.

    Returns:
        The log-sum-exp, or -inf for an empty input.
    """
    if not values:
        return float("-inf")
    peak = max(values)
    if peak == float("-inf"):
        return float("-inf")
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def renyi_entropy(freqs: dict[str, int], alpha: float = 2.5) -> float:
    """Return the Renyi entropy of a token-frequency distribution (nats).

    Args:
        freqs: Token to count.
        alpha: Renyi order; `alpha == 1` falls back to Shannon entropy.

    Returns:
        The Renyi entropy in nats, 0.0 for an empty distribution.
    """
    total = sum(freqs.values())
    if total <= 0:
        return 0.0

    # entropy of the probability distribution
    probs = [count / total for count in freqs.values() if count > 0]
    if alpha == 1.0:
        return -sum(p * math.log(p) for p in probs)
    log_sum = _logsumexp([alpha * math.log(p) for p in probs])
    return log_sum / (1.0 - alpha)


def renyi_efficiency(freqs: dict[str, int], alpha: float = 2.5) -> float:
    """Return the Renyi efficiency of a token-frequency distribution.

    Efficiency normalizes Renyi entropy by `log(V_used)`, the log of the number
    of distinct observed token types (Zouhar et al., 2023). It lies in `[0, 1]`;
    higher is better and a uniform distribution scores 1.

    Args:
        freqs: Token to count.
        alpha: Renyi order.

    Returns:
        Efficiency in `[0, 1]`; 0.0 when fewer than two types occur.
    """
    vocab_used = sum(1 for count in freqs.values() if count > 0)
    if vocab_used <= 1:
        return 0.0

    # clamp floating-point overshoot; efficiency is defined on [0, 1]
    efficiency = renyi_entropy(freqs, alpha) / math.log(vocab_used)
    return min(1.0, max(0.0, efficiency))


# ===============================
# Boundary helpers
# ===============================


def _boundary_positions(spans: list[tuple[str, int, int]], form_len: int) -> list[int]:
    """Return the sorted character boundary positions implied by token spans.

    Works for any scheme: byte-level tokens that share a character span simply
    contribute the same positions. Includes the endpoints 0 and `form_len`.

    Args:
        spans: `(piece, start, end)` token spans.
        form_len: Character length of the form.

    Returns:
        Sorted distinct boundary offsets within `[0, form_len]`.
    """
    # collect the span endpoints inside the form
    positions = {0, form_len}
    for _piece, start, end in spans:
        if 0 <= start <= form_len:
            positions.add(start)
        if 0 <= end <= form_len:
            positions.add(end)
    return sorted(positions)


def _token_spans(tokenizer: TokenizerSpec, form: str) -> list[tuple[str, int, int]] | None:
    """Return the token spans for `form`, or None when they do not tile it.

    Args:
        tokenizer: The tokenizer under evaluation.
        form: A surface word form.

    Returns:
        `(piece, start, end)` spans whose
            union covers every character of `form`, or None otherwise.
    """
    spans = tokenizer.encode_offsets(form)
    if not spans:
        return None

    # the spans must cover every character
    covered = set()
    for _piece, start, end in spans:
        covered.update(range(start, end))
    if covered != set(range(len(form))):
        return None
    return spans


def _segments(spans: list[tuple[str, int, int]], form: str) -> list[str]:
    """Return the surface segments between consecutive token boundaries.

    Args:
        spans: `(piece, start, end)` token spans.
        form: The form the spans cover.

    Returns:
        Surface substrings delimited by the token boundaries.
    """
    positions = _boundary_positions(spans, len(form))
    return [form[positions[i] : positions[i + 1]] for i in range(len(positions) - 1)]


def _reliable_forms(lexicon: MorphLexicon, max_forms: int | None):
    """Yield reliable segmentations, optionally truncated for speed.

    Args:
        lexicon: The gold lexicon.
        max_forms: Cap on the number of forms, or None.

    Yields:
        Each (optionally truncated) gold segmentation.
    """
    for index, segmentation in enumerate(lexicon.by_form.values()):
        if max_forms is not None and index >= max_forms:
            return
        yield segmentation


# ===============================
# Morphological metrics
# ===============================


def morph_score(
    tokenizer: TokenizerSpec,
    lexicon: MorphLexicon,
    *,
    max_forms: int | None = None,
) -> dict[str, float]:
    """Return micro-averaged morpheme-boundary precision, recall, and F1.

    A predicted boundary is correct when it coincides with a gold morpheme
    boundary. Counts are micro-aggregated over all reliable forms, so
    over-segmenting monomorphemic words lowers precision.

    Args:
        tokenizer: The tokenizer under evaluation.
        lexicon: The gold lexicon.
        max_forms: Cap on forms evaluated, or None for all.

    Returns:
        `precision`, `recall`, `f1` in `[0, 1]`, plus
            `coverage` (fraction of forms whose pieces aligned).
    """
    true_positive = 0
    predicted = 0
    gold = 0
    evaluated = 0
    total = 0

    # count the boundary matches per form
    for segmentation in _reliable_forms(lexicon, max_forms):
        total += 1
        spans = _token_spans(tokenizer, segmentation.form)
        if spans is None:
            continue
        evaluated += 1
        form_len = len(segmentation.form)
        gold_boundaries = set(segmentation.boundaries())
        pred_boundaries = {p for p in _boundary_positions(spans, form_len) if 0 < p < form_len}
        true_positive += len(pred_boundaries & gold_boundaries)
        predicted += len(pred_boundaries)
        gold += len(gold_boundaries)

    # micro-averaged precision, recall and F1
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": evaluated / total if total else 0.0,
    }


def _levenshtein(left: list[str], right: list[str]) -> int:
    """Return the segment-level Levenshtein distance between two sequences.

    Args:
        left: First sequence of segments.
        right: Second sequence of segments.

    Returns:
        Minimum single-segment insertions, deletions, and substitutions.
    """
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            cost = 0 if left_item == right_item else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def morph_edit_distance(
    tokenizer: TokenizerSpec,
    lexicon: MorphLexicon,
    *,
    max_forms: int | None = None,
) -> float:
    """Return the mean raw segment-edit distance to gold morphemes.

    Implements the MorphBPE paper's Morphological Edit Distance (arXiv
    2502.00894): a dynamic-programming alignment between a word's tokenizer
    segments and its gold morphemes, kept in **raw** (unnormalized) form and
    averaged over forms. The paper gives no closed-form expression, so the
    standard segment-level Levenshtein distance is used. Lower is better; 0
    means the tokenizer's segments equal the gold morphemes for every form.

    Args:
        tokenizer: The tokenizer under evaluation.
        lexicon: The gold lexicon.
        max_forms: Cap on forms evaluated, or None for all.

    Returns:
        Mean raw segment-edit distance (>= 0); lower is better.
    """
    total = 0.0
    count = 0

    # sum the segment edit distances over the forms
    for segmentation in _reliable_forms(lexicon, max_forms):
        spans = _token_spans(tokenizer, segmentation.form)
        if spans is None:
            continue
        segments = _segments(spans, segmentation.form)
        total += _levenshtein(segments, segmentation.morphemes)
        count += 1
    return total / count if count else 0.0


def morph_form_stats(
    tokenizer: TokenizerSpec,
    segmentations: Sequence[MorphemeSegmentation],
) -> dict[str, list[int]]:
    """Emit per-form sufficient statistics for the boundary morph metrics.

    Encodes each gold form once and records, in form order, the counts that
    MorphScore F1 and Morph-Edit-Distance decompose into. Forms whose token
    spans do not tile the surface form are marked invalid (zeroed) so that all
    tokenizers produce arrays of equal length, aligned by form index; the
    aggregation restricts to forms valid across every compared tokenizer before
    bootstrapping over forms.

    Args:
        tokenizer: The tokenizer under evaluation.
        segmentations: The shared, deterministic
            sample of gold segmentations.

    Returns:
        Keys `tp`, `predicted`, `gold` (boundary counts for
            F1), `edit` (segment-edit distance to gold morphemes), and `valid`
            (1 when the form tiled, else 0), each a list aligned by form index.
    """
    tp: list[int] = []
    predicted: list[int] = []
    gold: list[int] = []
    edit: list[int] = []
    valid: list[int] = []

    # record the counts per form, zeroed when the spans do not tile
    for segmentation in segmentations:
        spans = _token_spans(tokenizer, segmentation.form)
        if spans is None:
            tp.append(0)
            predicted.append(0)
            gold.append(0)
            edit.append(0)
            valid.append(0)
            continue
        form_len = len(segmentation.form)
        gold_boundaries = set(segmentation.boundaries())
        pred_boundaries = {p for p in _boundary_positions(spans, form_len) if 0 < p < form_len}
        tp.append(len(pred_boundaries & gold_boundaries))
        predicted.append(len(pred_boundaries))
        gold.append(len(gold_boundaries))
        edit.append(_levenshtein(_segments(spans, segmentation.form), segmentation.morphemes))
        valid.append(1)

    return {"tp": tp, "predicted": predicted, "gold": gold, "edit": edit, "valid": valid}


def _ending_start(segmentation: MorphemeSegmentation) -> int:
    """Return the offset where a stem-ending cut's ending starts.

    Args:
        segmentation: A gold cut into one stem, optionally followed by one ending.

    Returns:
        The stem's length; the form's length when it has no ending.

    Raises:
        ValueError: If the cut is not one stem optionally followed by one ending.
    """
    if segmentation.labels not in (["stem"], ["stem", "suffix"]):
        raise ValueError(
            f"form {segmentation.form!r} is cut as {segmentation.labels}, not one stem and an optional ending"
        )
    return len(segmentation.morphemes[0])


def morph_part_stats(
    tokenizer: TokenizerSpec,
    segmentations: Sequence[MorphemeSegmentation],
) -> dict[str, list]:
    """Emit per-form stem and ending statistics, aligned by form index.

    Each gold form is cut into a stem and an ending, which may be empty. A form
    is scored as follows; one whose token spans do not tile it is marked
    invalid and scores nothing, so all tokenizers yield arrays of equal length.

    - Tokens per form: the number of tokens.
    - Stem integrity: 1 when no token boundary falls strictly inside the stem
      and, for a form with an ending, a boundary falls at the stem's end.
    - Ending integrity, for a form with an ending: 1 when a boundary falls at
      the ending's start and none inside it.
    - Stem cut: the tokens that overlap the stem, so a token straddling stem
      and ending makes it differ; `paradigm_consistency` compares them.

    Args:
        tokenizer: The tokenizer under evaluation.
        segmentations: Gold stem-ending cuts.

    Returns:
        Keys `valid` (1 when the form tiled), `n_tokens`, `stem_intact` and
            `ending_intact` (each 0 or 1, or `SKIPPED` when skipped: an invalid form,
            or a form without an ending for `ending_intact`) and `stem_cut`
            (a tuple of pieces, empty for an invalid form).

    Raises:
        ValueError: If a cut is not one stem optionally followed by one ending.
    """
    stats: dict[str, list] = {"valid": [], "n_tokens": [], "stem_intact": [], "ending_intact": [], "stem_cut": []}

    # score each form, marking those whose spans do not tile
    for segmentation in segmentations:
        stem_end = _ending_start(segmentation)
        spans = _token_spans(tokenizer, segmentation.form)
        if spans is None:
            for key, skipped in (("valid", 0), ("n_tokens", 0), ("stem_intact", SKIPPED), ("ending_intact", SKIPPED)):
                stats[key].append(skipped)
            stats["stem_cut"].append(())
            continue
        form_len = len(segmentation.form)
        boundaries = set(_boundary_positions(spans, form_len))
        has_ending = stem_end < form_len
        inside_stem = any(0 < position < stem_end for position in boundaries)
        inside_ending = any(stem_end < position < form_len for position in boundaries)
        stats["valid"].append(1)
        stats["n_tokens"].append(len(spans))
        stats["stem_intact"].append(int(not inside_stem and (not has_ending or stem_end in boundaries)))
        stats["ending_intact"].append(int(stem_end in boundaries and not inside_ending) if has_ending else SKIPPED)
        stats["stem_cut"].append(tuple(piece for piece, start, _end in spans if start < stem_end))
    return stats


def paradigm_consistency(stem_cuts: Sequence[Hashable]) -> float | None:
    """Return the share of a lexeme's forms whose stem cut is the lexeme's most common one.

    Args:
        stem_cuts: The stem cut of each scored form of one lexeme, as
            `morph_part_stats` gives them, or any equal-for-equal key of it.

    Returns:
        The modal share in `(0, 1]`; None for a lexeme with fewer than two forms.
    """
    if len(stem_cuts) < 2:
        return None
    return Counter(stem_cuts).most_common(1)[0][1] / len(stem_cuts)


#: Default cap on sampled word pairs per inverted-index group for consistency.
_DEFAULT_MAX_PAIRS_PER_GROUP = 200


def _build_index(keys_per_form: dict[str, set[str]]) -> dict[str, list[str]]:
    """Invert a form-to-keys mapping into a key-to-forms index.

    Args:
        keys_per_form: Form to its key set (tokens or
            morphemes).

    Returns:
        Key to the forms that contain it.
    """
    index: dict[str, list[str]] = {}
    for form, keys in keys_per_form.items():
        for key in keys:
            index.setdefault(key, []).append(form)
    return index


def _grouped_pairs(
    index: dict[str, list[str]],
    max_pairs_per_group: int,
    rng: random.Random,
) -> set[tuple[str, str]]:
    """Sample distinct form pairs that co-occur in each index group.

    Args:
        index: Key to forms (e.g. morpheme to forms).
        max_pairs_per_group: Cap on pairs drawn per group.
        rng: Seeded RNG for reproducible sampling.

    Returns:
        Ordered `(form_a, form_b)` pairs.
    """
    pairs: set[tuple[str, str]] = set()

    # take all pairs of a small group, a sample of a large one
    for members in index.values():
        unique = sorted(set(members))
        if len(unique) < 2:
            continue
        total = len(unique) * (len(unique) - 1) // 2
        if total <= max_pairs_per_group:
            for i in range(len(unique)):
                for j in range(i + 1, len(unique)):
                    pairs.add((unique[i], unique[j]))
        else:
            # dedup against this group only: bounding the loop by its own draws
            # guarantees termination, as `total > max_pairs_per_group` distinct pairs exist
            local: set[tuple[str, str]] = set()
            while len(local) < max_pairs_per_group:
                first, second = rng.sample(unique, 2)
                local.add((first, second) if first < second else (second, first))
            pairs |= local
    return pairs


def morph_consistency_score(
    tokenizer: TokenizerSpec,
    lexicon: MorphLexicon,
    *,
    max_forms: int | None = None,
    max_pairs_per_group: int = _DEFAULT_MAX_PAIRS_PER_GROUP,
    seed: int = 0,
) -> float:
    """Return the morpheme/token consistency F1 (MorphBPE, arXiv 2502.00894).

    A pair of words is token-positive when their token sets intersect and
    morpheme-positive when their gold morpheme sets intersect. Over word pairs,
    precision is `P(share morpheme | share token)` and recall is
    `P(share token | share morpheme)`; the score is their F1. The paper samples
    pairs with k-means clustering and bootstrapping; this computes the same
    quantities directly from inverted indices (token to forms, morpheme to
    forms), sampling at most `max_pairs_per_group` pairs per group so it stays
    tractable and reproducible.

    Args:
        tokenizer: The tokenizer under evaluation.
        lexicon: The gold lexicon.
        max_forms: Cap on forms evaluated, or None for all.
        max_pairs_per_group: Cap on sampled pairs per index group.
        seed: Seed for reproducible pair sampling.

    Returns:
        Consistency F1 in `[0, 1]`; higher is better.
    """
    return morph_consistency_over(
        tokenizer,
        _reliable_forms(lexicon, max_forms),
        max_pairs_per_group=max_pairs_per_group,
        seed=seed,
    )


def morph_consistency_over(
    tokenizer: TokenizerSpec,
    segmentations: Iterable[MorphemeSegmentation],
    *,
    max_pairs_per_group: int = _DEFAULT_MAX_PAIRS_PER_GROUP,
    seed: int = 0,
) -> float:
    """Return the morpheme/token consistency F1 over an explicit form list.

    Same quantity as `morph_consistency_score` but computed over a caller-given
    iterable of segmentations (e.g. the shared morph sample) instead of the
    whole lexicon. It stays a global point estimate: the inverted-index pair
    statistics do not decompose into per-form sufficient stats, so no CI is
    attached to it.

    Args:
        tokenizer: The tokenizer under evaluation.
        segmentations: The forms to score.
        max_pairs_per_group: Cap on sampled pairs per index group.
        seed: Seed for reproducible pair sampling.

    Returns:
        Consistency F1 in `[0, 1]`; higher is better.
    """
    # collect the token and morpheme sets per form
    token_sets: dict[str, set[str]] = {}
    morph_sets: dict[str, set[str]] = {}
    for segmentation in segmentations:
        form = segmentation.form
        token_sets[form] = set(tokenizer.encode(form))
        morph_sets[form] = set(segmentation.morphemes)

    # sample the pairs sharing a morpheme and sharing a token
    morph_pairs = _grouped_pairs(_build_index(morph_sets), max_pairs_per_group, random.Random(seed))
    token_pairs = _grouped_pairs(_build_index(token_sets), max_pairs_per_group, random.Random(seed))
    if not morph_pairs or not token_pairs:
        return 0.0

    # recall: of morpheme-sharing pairs, the share that also share a token
    recall = sum(bool(token_sets[a] & token_sets[b]) for a, b in morph_pairs) / len(morph_pairs)

    # precision: of token-sharing pairs, the share that also share a morpheme
    precision = sum(bool(morph_sets[a] & morph_sets[b]) for a, b in token_pairs) / len(token_pairs)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
