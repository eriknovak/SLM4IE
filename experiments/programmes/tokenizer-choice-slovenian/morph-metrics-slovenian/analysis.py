"""Score the 24 Slovene tokenizers on candidate morph metrics and table whether they separate boundary-F1 ties.

`data` marks each held-out lexeme as seen or unseen in the training sample:
unseen when none of its forms occurs there as a word (D5, M1). It then tables
the held-out forms per word class, checking status and presence, the
statistics behind the record's `## Datasets` rows.

`scores` scores every tokenizer of morph-gold-slovenian on the held-out forms
of the Sloleks 3.2 gold, caches the per-form scores, and writes the tables. It
first fixes the tokenizer comparisons morpheme-boundary F1 ties on the manually
checked forms: tokenizers that cut at least 99.9% of those forms alike are
merged into one (D7), and two tokenizers are tied when the 95% interval of
their F1 difference, over lexeme resamples shared by all tokenizers, lies
inside plus or minus 0.005 F1 (D3, M5).

Run it with:

    uv run --group analysis python experiments/programmes/tokenizer-choice-slovenian/morph-metrics-slovenian/analysis.py data
    uv run --group analysis python experiments/programmes/tokenizer-choice-slovenian/morph-metrics-slovenian/analysis.py scores
"""

import argparse
import csv
import dataclasses
import hashlib
import inspect
import json
import logging
import re
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from slm4ie.tokenizers import stats as st
from slm4ie.tokenizers.corpus import iter_sample
from slm4ie.tokenizers.evaluate import load_tokenizer_artifact
from slm4ie.tokenizers.metrics import morph_form_stats, morph_part_stats, paradigm_consistency
from slm4ie.tokenizers.morphology import MorphemeSegmentation, load_lexicon
from slm4ie.utils.config import load_yaml
from slm4ie.utils.io import open_output, open_text_stream
from slm4ie.utils.parallel import run_parallel
from slm4ie.utils.versioning import file_sha256

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
ANALYSIS_CONFIG = HERE / "configs" / "analysis.yaml"

# bootstrap draws per matrix product; bounds the draw matrix at about 50 MB
BOOTSTRAP_BATCH = 100
# bytes of the digest that names one form's cut
CUT_DIGEST_BYTES = 8
# JOS category letters of the word classes Sloleks 3.2 splits
WORD_CLASSES = {"S": "noun", "P": "adjective", "G": "verb", "R": "adverb"}
# a training-sample word for M1: a maximal run of letters, digits and hyphens
WORD = re.compile(r"(?:[^\W_]|-)+")
# documents per chunk when searching the training sample
CHUNK_DOCS = 5000


@dataclasses.dataclass(frozen=True)
class AnalysisConfig:
    """The data files and settings of `configs/analysis.yaml`.

    Attributes:
        gold: The Sloleks 3.2 gold cut to the held-out forms.
        form_counts: Each held-out form's count in the evaluation sample.
        tokenizers_root: The parent's tokenizer folders.
        train_sample: The training sample the tokenizers trained on.
        lexeme_presence: Each held-out lexeme's seen or unseen flag (M1).
        scores_cache: One file pair of per-form scores per tokenizer.
        keys: Run keys of the ranked tokenizers, `<algorithm>-<size>`.
        n_resamples: Bootstrap draws.
        ci_level: Central mass of every interval.
        seed: Seed of the draws.
        tie_margin: Half-width inside which a paired F1 interval is a tie.
        alike_share: Share of manual forms on which tokenizers that cut
            alike must agree.
        max_workers: Tokenizers scored at once.
    """

    gold: Path
    form_counts: Path
    tokenizers_root: Path
    train_sample: Path
    lexeme_presence: Path
    scores_cache: Path
    keys: tuple[str, ...]
    n_resamples: int
    ci_level: float
    seed: int
    tie_margin: float
    alike_share: float
    max_workers: int


def load_analysis_config(path: Path) -> AnalysisConfig:
    """Load `configs/analysis.yaml`.

    Args:
        path: The analysis config.

    Returns:
        Its paths and settings.

    Raises:
        KeyError: If a section or key is missing.
    """
    raw = load_yaml(path)
    paths = raw["paths"]
    return AnalysisConfig(
        gold=Path(paths["gold"]),
        form_counts=Path(paths["form_counts"]),
        tokenizers_root=Path(paths["tokenizers"]),
        train_sample=Path(paths["train_sample"]),
        lexeme_presence=Path(paths["lexeme_presence"]),
        scores_cache=Path(paths["scores_cache"]),
        keys=tuple(f"{name}-{size}" for name in raw["tokenizers"] for size in sorted(raw["vocab_sizes"])),
        n_resamples=int(raw["stats"]["n_resamples"]),
        ci_level=float(raw["stats"]["ci_level"]),
        seed=int(raw["stats"]["seed"]),
        tie_margin=float(raw["ties"]["margin"]),
        alike_share=float(raw["ties"]["alike_share"]),
        max_workers=int(raw["scoring"]["max_workers"]),
    )


# ===============================
# Lexemes Seen in Training (`data`)
# ===============================

# the lowercased held-out forms, shared with the search workers by fork
_FORM_KEYS: set[str] = set()


def _words_found(texts: list[str]) -> set[str]:
    """Return the held-out forms that occur as words in a chunk of documents.

    Args:
        texts: The documents.

    Returns:
        The lowercased forms found.
    """
    found: set[str] = set()
    for text in texts:
        found.update(word for word in WORD.findall(text.lower()) if word in _FORM_KEYS)
    return found


def _chunks(texts: Iterable[str], size: int) -> Iterator[list[str]]:
    """Group documents into lists of `size`, the last one shorter.

    Args:
        texts: The documents.
        size: Documents per chunk.

    Yields:
        Each chunk.
    """
    chunk: list[str] = []
    for text in texts:
        chunk.append(text)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def find_forms_in_sample(path: Path, forms: Iterable[str], workers: int) -> set[str]:
    """Search a sample for the forms that occur in it as words (M1).

    A word is a maximal run of letters, digits and hyphens; words and forms are
    compared lowercased.

    Args:
        path: The sample file, one document per line.
        forms: The forms searched for.
        workers: Processes searching chunks at once.

    Returns:
        The lowercased forms found.
    """
    _FORM_KEYS.clear()
    _FORM_KEYS.update(form.lower() for form in forms)
    found: set[str] = set()
    with Pool(workers) as pool:
        chunks = pool.imap_unordered(_words_found, _chunks(iter_sample(path), CHUNK_DOCS))
        for chunk_found in tqdm(chunks, desc=f"search {path.name}", unit="chunk"):
            found |= chunk_found
    return found


def lexeme_presence(gold: list[MorphemeSegmentation], found: set[str]) -> dict[str, bool]:
    """Mark each lexeme as seen when any of its forms was found (D5).

    Args:
        gold: The held-out forms, each carrying its lexeme.
        found: The lowercased forms found in the training sample.

    Returns:
        Lexeme id to True when seen, in the gold's order of first appearance.
    """
    seen: dict[str, bool] = {}
    for segmentation in gold:
        seen[segmentation.lexeme] = seen.get(segmentation.lexeme, False) or segmentation.form.lower() in found
    return seen


def save_presence(presence: dict[str, bool], path: Path) -> Path:
    """Write one `{"lexeme", "seen"}` line per held-out lexeme.

    Args:
        presence: Lexeme id to its flag.
        path: Destination `.jsonl.gz` path.

    Returns:
        `path`, for chaining.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_output(path) as out:
        for lexeme, seen in presence.items():
            out.write(json.dumps({"lexeme": lexeme, "seen": seen}) + "\n")
    return path


def load_presence(path: Path) -> dict[str, bool]:
    """Read the flags `save_presence` wrote.

    Args:
        path: The `.jsonl.gz` flags file.

    Returns:
        Lexeme id to True when seen in the training sample.
    """
    with open_text_stream(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["lexeme"]: row["seen"] for row in rows}


def heldout_form_rows(
    gold: list[MorphemeSegmentation], counts: dict[str, int], presence: dict[str, bool]
) -> list[dict[str, Any]]:
    """Count the held-out lexemes and forms per word class, checking status and presence.

    Args:
        gold: The held-out forms.
        counts: Each form's count in the evaluation sample.
        presence: Each lexeme's seen flag.

    Returns:
        One row per word class, status and presence, most forms first, with
            its lexemes, forms, forms with an ending and evaluation-sample
            occurrences.
    """
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for segmentation in gold:
        key = (
            WORD_CLASSES.get((segmentation.msd or "?")[:1], "other"),
            "manual" if segmentation.verified else "automatic",
            "seen" if presence[segmentation.lexeme] else "unseen",
        )
        group = groups.setdefault(key, {"lexemes": set(), "forms": 0, "forms_with_ending": 0, "occurrences": 0})
        group["lexemes"].add(segmentation.lexeme)
        group["forms"] += 1
        group["forms_with_ending"] += len(segmentation.morphemes) > 1
        group["occurrences"] += counts[segmentation.form]
    rows = [
        {
            "word_class": word_class,
            "status": status,
            "training_sample": seen,
            "lexemes": len(group["lexemes"]),
            "forms": group["forms"],
            "forms_with_ending": group["forms_with_ending"],
            "eval_sample_occurrences": group["occurrences"],
        }
        for (word_class, status, seen), group in groups.items()
    ]
    return sorted(rows, key=lambda row: -row["forms"])


def heldout_summary_rows(gold: list[MorphemeSegmentation], presence: dict[str, bool]) -> list[dict[str, Any]]:
    """Summarise the held-out forms for the record's stats grid.

    Args:
        gold: The held-out forms.
        presence: Each lexeme's seen flag.

    Returns:
        One `statistic, value, note` row per tile.
    """
    manual = [segmentation for segmentation in gold if segmentation.verified]
    manual_lexemes = {segmentation.lexeme for segmentation in manual}
    return [
        {"statistic": "forms", "value": len(gold), "note": "held-out Sloleks 3.2 forms"},
        {"statistic": "lexemes", "value": len(presence), "note": ""},
        {"statistic": "manual forms", "value": len(manual), "note": "the slice every clause reads"},
        {"statistic": "manual lexemes", "value": len(manual_lexemes), "note": "the unit each bootstrap resamples"},
        {
            "statistic": "unseen manual lexemes",
            "value": sum(not presence[lexeme] for lexeme in manual_lexemes),
            "note": "no form in the training sample",
        },
    ]


def build_data(cfg: AnalysisConfig, force: bool) -> None:
    """Flag every held-out lexeme as seen or unseen in the training sample and table the held-out forms.

    Args:
        cfg: The analysis config.
        force: Search the training sample again although the flags exist.
    """
    # flag the lexemes, unless already flagged
    gold = list(load_lexicon(cfg.gold).by_form.values())
    if force or not cfg.lexeme_presence.exists():
        found = find_forms_in_sample(cfg.train_sample, (segmentation.form for segmentation in gold), cfg.max_workers)
        save_presence(lexeme_presence(gold, found), cfg.lexeme_presence)
    presence = load_presence(cfg.lexeme_presence)

    # write the dataset statistics
    counts = load_form_counts(cfg.form_counts)
    write_csv(TABLES_DIR / "dataset-heldout-forms-statistics.csv", heldout_form_rows(gold, counts, presence))
    write_csv(TABLES_DIR / "dataset-heldout-forms-summary.csv", heldout_summary_rows(gold, presence))
    logger.info(
        "Held-out lexemes unseen in the training sample: %d of %d", list(presence.values()).count(False), len(presence)
    )


# ===============================
# Per-Form Scores (`scores`)
# ===============================

# the gold, shared with the scoring workers by fork, never pickled per task
_GOLD: list[MorphemeSegmentation] = []


def value_digest(value: Any) -> int:
    """Name a JSON-serialisable value by a signed 64-bit digest, stable across processes.

    Args:
        value: The value, such as a list of offsets or of pieces.

    Returns:
        The digest, equal for equal values.
    """
    digest = hashlib.blake2b(json.dumps(value, ensure_ascii=False).encode("utf-8"), digest_size=CUT_DIGEST_BYTES)
    return int.from_bytes(digest.digest(), "little", signed=True)


def cut_digest(spans: list[tuple[str, int, int]], form_len: int) -> int:
    """Name a form's cut by a digest of its internal token boundaries.

    Two tokenizers cut a form alike when their boundaries fall at the same
    character offsets, whatever their pieces are called (D7).

    Args:
        spans: `(piece, start, end)` token spans.
        form_len: Character length of the form.

    Returns:
        A signed 64-bit digest, equal for equal boundary sets.
    """
    return value_digest(sorted({p for _piece, start, end in spans for p in (start, end) if 0 < p < form_len}))


def scoring_digest(cfg: AnalysisConfig) -> str:
    """Hash the gold and the scoring code, so an edit to either rescores.

    Args:
        cfg: The analysis config.

    Returns:
        A SHA-256 hex digest.
    """
    parts = [file_sha256(cfg.gold), *(inspect.getsource(f) for f in (score_tokenizer, cut_digest, value_digest))]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def cache_key(digest: str, artifact_dir: Path) -> str:
    """Name the inputs of one tokenizer's cached scores: the shared digest and its files.

    Args:
        digest: The `scoring_digest`.
        artifact_dir: The tokenizer's folder.

    Returns:
        A SHA-256 hex digest over the digest and each file's name, size and
            modification time.
    """
    listing = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in sorted(artifact_dir.iterdir())]
    return hashlib.sha256(f"{digest}\n{listing}".encode("utf-8")).hexdigest()


def is_cached(key: str, cache_dir: Path, expected: str) -> bool:
    """Tell whether a tokenizer's cached scores were made from the inputs `expected` names.

    Args:
        key: Run key.
        cache_dir: The scores cache.
        expected: The `cache_key` of the current inputs.

    Returns:
        True when both cache files exist and the summary carries `expected`.
    """
    summary = cache_dir / f"{key}.json"
    if not summary.exists() or not (cache_dir / f"{key}.npz").exists():
        return False
    return json.loads(summary.read_text(encoding="utf-8")).get("cache_key") == expected


def score_tokenizer(key: str, *, tokenizers_root: Path, cache_dir: Path, digest: str) -> str:
    """Score one tokenizer on every held-out form and cache the per-form scores.

    Writes `<key>.npz` with arrays aligned to the gold's form order: the
    boundary counts of F1 (`tp`, `predicted`, `gold`), whether the tokens tile
    the form (`valid`), the number of tokens, the digest of the cut, stem and
    ending integrity (`stem_intact`, `ending_intact`, -1 where skipped) and the
    digest of the stem cut (`stem_cut`) of M2, and `<key>.json` with the
    `cache_key` of the inputs.

    Args:
        key: Run key (`<algorithm>-<vocab size>`).
        tokenizers_root: The parent's tokenizer folders.
        cache_dir: Where the two files go.
        digest: The `scoring_digest` of the shared inputs.

    Returns:
        The key, once both files are written.
    """
    # boundary counts per form
    tokenizer = load_tokenizer_artifact(tokenizers_root / key)
    arrays = {stat: np.asarray(values, dtype=np.int16) for stat, values in morph_form_stats(tokenizer, _GOLD).items()}
    arrays.pop("edit")

    # token count and cut per form
    spans = [tokenizer.encode_offsets(segmentation.form) for segmentation in _GOLD]
    arrays["n_tokens"] = np.asarray([len(form_spans) for form_spans in spans], dtype=np.int16)
    arrays["cut"] = np.asarray(
        [cut_digest(form_spans, len(segmentation.form)) for form_spans, segmentation in zip(spans, _GOLD)],
        dtype=np.int64,
    )

    # stem and ending integrity and the stem cut per form (M2)
    parts = morph_part_stats(tokenizer, _GOLD)
    arrays["stem_intact"] = np.asarray(parts["stem_intact"], dtype=np.int8)
    arrays["ending_intact"] = np.asarray(parts["ending_intact"], dtype=np.int8)
    arrays["stem_cut"] = np.asarray([value_digest(cut) for cut in parts["stem_cut"]], dtype=np.int64)

    # write the cache pair
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_dir / f"{key}.npz", **arrays)
    summary = {"key": key, "cache_key": cache_key(digest, tokenizers_root / key), "forms": len(_GOLD)}
    (cache_dir / f"{key}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return key


def score_all(cfg: AnalysisConfig, force: bool) -> None:
    """Score the tokenizers missing from the cache, or all of them with `force`.

    Args:
        cfg: The analysis config.
        force: Rescore tokenizers already cached.

    Raises:
        RuntimeError: If a tokenizer fails to score.
    """
    digest = scoring_digest(cfg)
    todo = [
        key
        for key in cfg.keys
        if force or not is_cached(key, cfg.scores_cache, cache_key(digest, cfg.tokenizers_root / key))
    ]
    if not todo:
        return
    settings = {"tokenizers_root": cfg.tokenizers_root, "cache_dir": cfg.scores_cache, "digest": digest}
    _, failures = run_parallel(
        score_tokenizer, todo, max_workers=cfg.max_workers, desc="score tokenizers", kwargs_for=lambda _key: settings
    )
    if failures:
        raise RuntimeError(f"tokenizers failed to score: {[key for key, _error in failures]}") from failures[0][1]


def load_scores(keys: tuple[str, ...], cache_dir: Path, n_forms: int) -> dict[str, np.ndarray]:
    """Stack the cached per-form scores of every tokenizer.

    Args:
        keys: Run keys, in table order.
        cache_dir: The scores cache.
        n_forms: The held-out forms every cached array must be aligned to.

    Returns:
        Score name to a `(tokenizers, forms)` array.

    Raises:
        ValueError: If a cached array does not hold one score per form.
    """
    arrays = [np.load(cache_dir / f"{key}.npz") for key in keys]
    for key, array in zip(keys, arrays):
        if len(array["valid"]) != n_forms:
            raise ValueError(f"cached scores of {key} hold {len(array['valid'])} forms, the gold {n_forms}")
    return {name: np.stack([array[name] for array in arrays]) for name in arrays[0].files}


# ===============================
# Metric Inputs per Form (M2, M3)
# ===============================


@dataclasses.dataclass(frozen=True)
class FormTable:
    """What the bootstrap needs to know about each held-out form, in the gold's order.

    Attributes:
        lexemes: The lexeme each form is resampled under.
        manual: Whether the form was checked by hand.
        word_classes: The form's word class, or `other`.
        weights: The form's evaluation-sample count plus one (H4).
        seen: Whether the form's lexeme occurs in the training sample (M1).
    """

    lexemes: np.ndarray
    manual: np.ndarray
    word_classes: np.ndarray
    weights: np.ndarray
    seen: np.ndarray


def load_form_counts(path: Path) -> dict[str, int]:
    """Read the parent's per-form counts in the evaluation sample.

    Args:
        path: The `.jsonl.gz` counts file.

    Returns:
        Form to its count.
    """
    with open_text_stream(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["form"]: row["count"] for row in rows}


def form_table(gold: list[MorphemeSegmentation], counts: dict[str, int], presence: dict[str, bool]) -> FormTable:
    """Collect each form's lexeme, slice, word class, weight and seen flag.

    Args:
        gold: The held-out forms.
        counts: Each form's count in the evaluation sample.
        presence: Each lexeme's seen flag.

    Returns:
        The per-form table.

    Raises:
        KeyError: If a form has no count or a lexeme no flag, which means the
            inputs come from another gold.
    """
    return FormTable(
        lexemes=np.asarray([segmentation.lexeme for segmentation in gold]),
        manual=np.asarray([bool(segmentation.verified) for segmentation in gold]),
        word_classes=np.asarray([WORD_CLASSES.get((segmentation.msd or "?")[:1], "other") for segmentation in gold]),
        weights=np.asarray([counts[segmentation.form] + 1 for segmentation in gold], dtype=float),
        seen=np.asarray([presence[segmentation.lexeme] for segmentation in gold]),
    )


def class_mix_weights(word_classes: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Weight the forms of a group so its word classes take the shares they have over all forms (Q2).

    Args:
        word_classes: Word class per form.
        group: `(forms,)` the forms of the group, such as the unseen lexemes'.

    Returns:
        Per-form weight: a class's share over all forms over its share in the
            group, for the group's forms; zero elsewhere.
    """
    weights = np.zeros(len(word_classes))
    for word_class in np.unique(word_classes[group]):
        in_class = word_classes == word_class
        weights[group & in_class] = in_class.mean() / (group & in_class).sum() * group.sum()
    return weights


def paradigm_ratio(stem_cuts: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spread each lexeme's paradigm consistency over its forms, so per-lexeme sums give it back.

    A lexeme with `n` scored forms and consistency `c` gives each form `c / n`
    over `1 / n`, so its sums are `c` over 1 and the ratio of sums over
    lexemes is the mean consistency. Lexemes with one form give zeros.

    Args:
        stem_cuts: `(tokenizers, forms)` stem-cut digests.
        units: Lexeme index per form.

    Returns:
        Numerator and denominator, each `(tokenizers, forms)`.
    """
    numerator = np.zeros(stem_cuts.shape)
    denominator = np.zeros(stem_cuts.shape)
    order = np.argsort(units, kind="stable")
    for members in np.split(order, np.flatnonzero(np.diff(units[order])) + 1):
        if len(members) < 2:
            continue
        for row in range(len(stem_cuts)):
            consistency = paradigm_consistency(stem_cuts[row, members].tolist())
            numerator[row, members] = consistency / len(members)
            denominator[row, members] = 1 / len(members)
    return numerator, denominator


def metric_ratios(
    scores: dict[str, np.ndarray], forms: FormTable, mask: np.ndarray, units: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Express every metric as a ratio of per-form sums over the masked forms.

    Args:
        scores: The stacked per-form scores.
        forms: The per-form table.
        mask: `(forms,)` forms scored.
        units: Lexeme index per masked form.

    Returns:
        Metric name to its numerator and denominator, each `(tokenizers,
            masked forms)`: boundary F1, its frequency-weighted form (H4), stem
            and ending integrity, paradigm consistency, tokens per form, and
            boundary F1 on seen and on unseen lexemes, each reweighted to the
            word-class mix of all masked forms (Q2).
    """
    f1_top, f1_bottom = boundary_f1_ratio(scores, mask)
    ones = np.ones(f1_top.shape)
    ending = scores["ending_intact"][:, mask]
    ratios = {
        "boundary_f1": (f1_top, f1_bottom),
        "weighted_boundary_f1": (f1_top * forms.weights[mask], f1_bottom * forms.weights[mask]),
        "stem_integrity": (scores["stem_intact"][:, mask].astype(float), ones),
        "ending_integrity": (np.where(ending > 0, 1.0, 0.0), np.where(ending >= 0, 1.0, 0.0)),
        "paradigm_consistency": paradigm_ratio(scores["stem_cut"][:, mask], units),
        "tokens_per_form": (scores["n_tokens"][:, mask].astype(float), ones),
    }
    for name, group in (("seen", forms.seen[mask]), ("unseen", ~forms.seen[mask])):
        weight = class_mix_weights(forms.word_classes[mask], group)
        ratios[f"boundary_f1_{name}"] = (f1_top * weight, f1_bottom * weight)
    return ratios


def coverage_rows(ratios: dict[str, tuple[np.ndarray, np.ndarray]], units: np.ndarray, slice_name: str) -> list[dict]:
    """Count the forms and lexemes each metric scores, per tokenizer at most.

    Args:
        ratios: The metric ratios of one slice.
        units: Lexeme index per form of the slice.
        slice_name: The slice's name in the table.

    Returns:
        One row per metric with the forms and lexemes scored by every tokenizer.
    """
    rows = []
    for name, (_numerator, denominator) in ratios.items():
        scored = (denominator > 0).all(axis=0)
        rows.append(
            {"slice": slice_name, "metric": name, "forms": int(scored.sum()), "lexemes": len(np.unique(units[scored]))}
        )
    return rows


# ===============================
# Bootstrap over Lexemes
# ===============================


def bootstrap_ratios(
    ratios: dict[str, tuple[np.ndarray, np.ndarray]], units: np.ndarray, n_resamples: int, seed: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Score every ratio of per-form sums for every tokenizer, with one bootstrap over units.

    Each metric is a ratio of two sums over forms: boundary F1 is twice the
    true positives over the predicted plus gold boundaries. The per-form values
    are summed per unit, and each draw reweights the units by a multinomial
    count, so every ratio and every tokenizer shares the same draws and their
    differences are paired.

    Args:
        ratios: Metric name to its `(numerator, denominator)`
            per-form values, each `(tokenizers, forms)`.
        units: Per-form index of the unit a draw resamples, `0..U-1`.
        n_resamples: Bootstrap draws.
        seed: Seed of the draws.

    Returns:
        Metric name to its point value per tokenizer and its
            `(draws, tokenizers)` bootstrap values; zero where the denominator is.
    """
    # sum each numerator and denominator per unit
    n_units = int(units.max()) + 1
    columns = []
    for numerator, denominator in ratios.values():
        for row in range(len(numerator)):
            columns.append(np.bincount(units, weights=numerator[row], minlength=n_units))
            columns.append(np.bincount(units, weights=denominator[row], minlength=n_units))
    sums = np.stack(columns, axis=1)

    # reweight the units once per draw, in batches
    rng = np.random.default_rng(seed)
    draws = np.empty((n_resamples, sums.shape[1]))
    for start in range(0, n_resamples, BOOTSTRAP_BATCH):
        size = min(BOOTSTRAP_BATCH, n_resamples - start)
        draws[start : start + size] = rng.multinomial(n_units, np.full(n_units, 1 / n_units), size=size) @ sums

    # split the columns back into ratios
    def ratio(values: np.ndarray) -> np.ndarray:
        top, bottom = values[..., 0::2], values[..., 1::2]
        return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)

    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    width = sums.shape[1] // len(ratios)
    for position, name in enumerate(ratios):
        block = slice(width * position, width * (position + 1))
        result[name] = (ratio(sums.sum(axis=0)[block]), ratio(draws[:, block]))
    return result


def boundary_f1_ratio(scores: dict[str, np.ndarray], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boundary F1 as a ratio of per-form sums over the masked forms.

    Args:
        scores: The stacked per-form scores.
        mask: `(forms,)` forms scored.

    Returns:
        Twice the true positives and the predicted plus gold boundaries, each
            `(tokenizers, masked forms)`.
    """
    true_positive = scores["tp"][:, mask].astype(float)
    return 2 * true_positive, (scores["predicted"][:, mask] + scores["gold"][:, mask]).astype(float)


# ===============================
# Tied Comparisons (M5)
# ===============================


def merge_alike(cuts: np.ndarray, alike_share: float) -> list[list[int]]:
    """Group tokenizers that cut nearly every form alike (D7).

    Each tokenizer, in table order, joins the first group whose first member
    cuts at least `alike_share` of the forms as it does, else opens a group.

    Args:
        cuts: `(tokenizers, forms)` cut digests over the forms compared.
        alike_share: Share of forms two tokenizers must cut alike.

    Returns:
        Groups of tokenizer indices, each in table order, ordered by their
            first member; a tokenizer cut unlike all others is a group of one.
    """
    groups: list[list[int]] = []
    for index in range(len(cuts)):
        home = next((group for group in groups if np.mean(cuts[group[0]] == cuts[index]) >= alike_share), None)
        if home is None:
            groups.append([index])
        else:
            home.append(index)
    return groups


def paired_comparisons(
    point: np.ndarray, draws: np.ndarray, members: list[int], ci_level: float
) -> list[tuple[int, int, float, float, float]]:
    """Compare every pair of tokenizers by the paired interval of their difference (D3).

    Args:
        point: Point value per tokenizer.
        draws: `(draws, tokenizers)` bootstrap values on shared draws.
        members: The tokenizers compared, one per merged group.
        ci_level: Central mass of the interval.

    Returns:
        One `(a, b, difference, low, high)` per pair, `a` before `b` in
            `members`, the difference being `a` minus `b`.
    """
    rows = []
    for position, first in enumerate(members):
        for second in members[position + 1 :]:
            low, high = st.percentile_ci(draws[:, first] - draws[:, second], ci_level)
            rows.append((first, second, float(point[first] - point[second]), low, high))
    return rows


def is_tied(low: float, high: float, margin: float) -> bool:
    """Tell whether a paired interval of a boundary-F1 difference lies inside the tie margin (D3).

    Args:
        low: Lower bound of the interval.
        high: Upper bound of the interval.
        margin: Half-width of the margin.

    Returns:
        True when boundary F1 ties the two tokenizers.
    """
    return -margin < low and high < margin


def is_separated(low: float, high: float) -> bool:
    """Tell whether a paired interval of a difference excludes zero (D3).

    Args:
        low: Lower bound of the interval.
        high: Upper bound of the interval.

    Returns:
        True when the metric separates the two tokenizers.
    """
    return low > 0.0 or high < 0.0


def unpaired_ties(draws: np.ndarray, members: list[int], ci_level: float) -> int:
    """Count the pairs whose two separate intervals overlap, the scoping rule kept beside D3.

    Args:
        draws: `(draws, tokenizers)` bootstrap values.
        members: The tokenizers compared.
        ci_level: Central mass of each interval.

    Returns:
        The number of overlapping pairs.
    """
    bounds = {index: st.percentile_ci(draws[:, index], ci_level) for index in members}
    count = 0
    for position, first in enumerate(members):
        for second in members[position + 1 :]:
            (low_a, high_a), (low_b, high_b) = bounds[first], bounds[second]
            count += low_a <= high_b and low_b <= high_a
    return count


def algorithm_of(key: str) -> str:
    """Return the algorithm of a run key.

    Args:
        key: Run key, `<algorithm>-<vocab size>`.

    Returns:
        The algorithm.
    """
    return key.rsplit("-", 1)[0]


def tied_pair_rows(
    keys: tuple[str, ...], point: np.ndarray, comparisons: list[tuple[int, int, float, float, float]], margin: float
) -> list[dict[str, Any]]:
    """Table the comparisons boundary F1 ties under the paired rule.

    Args:
        keys: Run keys, in table order.
        point: Boundary F1 per tokenizer.
        comparisons: The paired comparisons.
        margin: The tie margin.

    Returns:
        One row per tied comparison.
    """
    return [
        {
            "tokenizer_a": keys[first],
            "tokenizer_b": keys[second],
            "f1_a": round(float(point[first]), 4),
            "f1_b": round(float(point[second]), 4),
            "difference": round(difference, 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
            "same_algorithm": algorithm_of(keys[first]) == algorithm_of(keys[second]),
        }
        for first, second, difference, low, high in comparisons
        if is_tied(low, high, margin)
    ]


def merged_group_rows(keys: tuple[str, ...], groups: list[list[int]]) -> list[dict[str, Any]]:
    """Table which tokenizer each one is compared as, after merging those that cut alike.

    Args:
        keys: Run keys, in table order.
        groups: The merged groups.

    Returns:
        One row per tokenizer, naming its group's first member as the
            tokenizer it is compared as, and the size of the group.
    """
    rows = [
        {"tokenizer": keys[index], "compared_as": keys[group[0]], "group_size": len(group)}
        for group in groups
        for index in group
    ]
    return sorted(rows, key=lambda row: keys.index(row["tokenizer"]))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write rows as a CSV with the first row's keys as header.

    Args:
        path: Destination file.
        rows: Rows sharing one key set.

    Returns:
        `path`, for chaining.

    Raises:
        ValueError: If `rows` is empty, which leaves no header to write.
    """
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


# ===============================
# Main
# ===============================


def build_scores(cfg: AnalysisConfig, force: bool) -> None:
    """Score every tokenizer and write the tables.

    Args:
        cfg: The analysis config.
        force: Rescore tokenizers already cached.
    """
    # load the gold and score the tokenizers
    _GOLD[:] = list(load_lexicon(cfg.gold).by_form.values())
    score_all(cfg, force)
    scores = load_scores(cfg.keys, cfg.scores_cache, len(_GOLD))

    # keep the manual forms every tokenizer tiles
    tiled = scores["valid"].all(axis=0).astype(bool)
    manual = tiled & np.asarray([bool(segmentation.verified) for segmentation in _GOLD])
    lexemes = np.asarray([segmentation.lexeme for segmentation in _GOLD])
    _, units = np.unique(lexemes[manual], return_inverse=True)
    logger.info("Manual forms every tokenizer tiles: %d of %d, %d lexemes", manual.sum(), len(_GOLD), units.max() + 1)

    # merge the tokenizers that cut alike and fix the tied comparisons (M5)
    groups = merge_alike(scores["cut"][:, manual], cfg.alike_share)
    members = [group[0] for group in groups]
    point, draws = bootstrap_ratios(
        {"boundary_f1": boundary_f1_ratio(scores, manual)}, units, cfg.n_resamples, cfg.seed
    )["boundary_f1"]
    comparisons = paired_comparisons(point, draws, members, cfg.ci_level)
    tied = tied_pair_rows(cfg.keys, point, comparisons, cfg.tie_margin)
    logger.info(
        "Boundary F1 ties %d of %d comparisons within ±%s; %d contain zero; %d overlap unpaired; %d merged groups",
        len(tied),
        len(comparisons),
        cfg.tie_margin,
        sum(not is_separated(low, high) for *_rest, low, high in comparisons),
        unpaired_ties(draws, members, cfg.ci_level),
        sum(len(group) > 1 for group in groups),
    )

    # build every metric's inputs on the manual and all forms (M2, M3)
    forms = form_table(_GOLD, load_form_counts(cfg.form_counts), load_presence(cfg.lexeme_presence))
    coverage = []
    for slice_name, mask in (("manual", manual), ("all", tiled)):
        _, slice_units = np.unique(forms.lexemes[mask], return_inverse=True)
        coverage += coverage_rows(metric_ratios(scores, forms, mask, slice_units), slice_units, slice_name)
    for row in coverage:
        logger.info("Scored by every tokenizer: %s", row)

    # write the tables
    write_csv(TABLES_DIR / "scoping-tied-pairs.csv", tied)
    write_csv(TABLES_DIR / "scoping-merged-tokenizers.csv", merged_group_rows(cfg.keys, groups))


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The step and its options.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    data = steps.add_parser("data", help="flag each held-out lexeme as seen or unseen and table the held-out forms")
    data.add_argument("--force", action="store_true", help="search the training sample again")
    scores = steps.add_parser("scores", help="score every tokenizer and write the tables")
    scores.add_argument("--force", action="store_true", help="rescore tokenizers already in the scores cache")
    return parser.parse_args()


def main() -> None:
    """Run the requested step."""
    args = get_args()

    # set up logging and load the config
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_analysis_config(ANALYSIS_CONFIG)

    # run the step
    if args.step == "data":
        build_data(cfg, args.force)
    elif args.step == "scores":
        build_scores(cfg, args.force)


if __name__ == "__main__":
    main()
