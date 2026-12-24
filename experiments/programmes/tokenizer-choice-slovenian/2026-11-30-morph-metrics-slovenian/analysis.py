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
inside plus or minus 0.005 F1 (D3, M5). It then bootstraps every metric over
lexemes on each slice, counts the tied comparisons each candidate separates,
computes Kendall's tau-b against boundary F1 and tokens per form, and reads the
vocabulary-size steps (Q1) and the seen-minus-unseen gaps (Q2) (M4).

Run it with:

    uv run --group analysis python experiments/programmes/tokenizer-choice-slovenian/2026-11-30-morph-metrics-slovenian/analysis.py data
    uv run --group analysis python experiments/programmes/tokenizer-choice-slovenian/2026-11-30-morph-metrics-slovenian/analysis.py scores

`data --force` searches the training sample again although its flags exist;
`scores --force` rescores the tokenizers already cached. The `figures` step
redraws the figures from the committed tables alone, as `scores` does once its
tables are written; it needs no tokenizers.
"""

import argparse
import csv
import dataclasses
import hashlib
import inspect
import json
import logging
import math
import re
import sys
from collections.abc import Iterable, Iterator
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import MultipleLocator
from datachart.charts import ForestChart, LineChart
from datachart.constants import LEGEND_LOCATION, LINE_MARKER, LINE_STYLE, SHOW_GRID, SORT
from datachart.utils import Grid
from scipy.stats import kendalltau
from tqdm import tqdm

from slm4ie.tokenizers import stats as st
from slm4ie.tokenizers.corpus import iter_sample
from slm4ie.tokenizers.evaluate import load_tokenizer_artifact
from slm4ie.tokenizers.metrics import (
    METRIC_DIRECTIONS,
    SKIPPED,
    morph_consistency_over,
    morph_form_stats,
    morph_part_stats,
    paradigm_consistency,
)
from slm4ie.tokenizers.morphology import MorphemeSegmentation, load_lexicon, split_lexemes
from slm4ie.tokenizers.train import parse_sweep_run_key
from slm4ie.utils.config import load_yaml
from slm4ie.utils.io import open_output, open_text_stream
from slm4ie.utils.parallel import run_parallel
from slm4ie.utils.versioning import file_sha256

# make the shared table helper importable
EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))
from create_assets import FULL_WIDTH, Claim, half_width, save_figure, save_table  # noqa: E402  — path set above

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"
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
# a metric's point value per tokenizer and its `(draws, tokenizers)` bootstrap values
Result = tuple[np.ndarray, np.ndarray]
# the candidate metric each tested clause reads
CLAUSE_METRICS = {
    "H1": "paradigm_consistency",
    "H2": "stem_integrity",
    "H3": "ending_integrity",
    "H4": "weighted_boundary_f1",
}
# the metrics Q1 reads along the vocabulary sizes
STEP_METRICS = ("boundary_f1", *CLAUSE_METRICS.values(), "tokens_per_form")
# the metrics a candidate's tau is read against, boundary F1 and tokens per form first
TAU_REFERENCES = ("boundary_f1", "tokens_per_form", "morph_edit_distance", "morph_consistency")
# the algorithms that train on the morpheme table, left out of a Q2 reading beside it (D5)
TABLE_ALGORITHMS = frozenset({"morphbpe", "morphpiece"})
METRIC_LABELS = {
    "boundary_f1": "boundary F1",
    "weighted_boundary_f1": "frequency-weighted boundary F1",
    "stem_integrity": "stem integrity",
    "ending_integrity": "ending integrity",
    "paradigm_consistency": "paradigm consistency",
    "tokens_per_form": "tokens per form",
    "morph_edit_distance": "Morph-Edit-Distance",
    "morph_consistency": "Morph-Consistency",
    "boundary_f1_seen": "boundary F1, seen lexemes",
    "boundary_f1_unseen": "boundary F1, unseen lexemes",
    "weighted_boundary_f1_multi_token": "frequency-weighted boundary F1, multi-token forms",
    "one_token_weight_share": "share of weight on one-token forms",
    "tokens_per_form_seen": "tokens per form, seen lexemes",
    "tokens_per_form_unseen": "tokens per form, unseen lexemes",
}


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
        separated_share: Share of the tied comparisons a candidate must
            separate (D4).
        tau_bar: Kendall's tau-b a candidate's interval must stay below (D4, D8).
        inflection: The Sloleks 3.2 stem-ending split, for the leakage audit.
        heldout_lexeme_share: The parent's held-out share of lexemes.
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
    separated_share: float
    tau_bar: float
    inflection: Path
    heldout_lexeme_share: float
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
        separated_share=float(raw["clauses"]["separated_share"]),
        tau_bar=float(raw["clauses"]["tau_bar"]),
        inflection=Path(paths["inflection"]),
        heldout_lexeme_share=float(raw["heldout_lexeme_share"]),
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
    # fork, so the workers inherit _FORM_KEYS; forkserver would start them empty
    with multiprocessing.get_context("fork").Pool(workers) as pool:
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


def presence_key(cfg: AnalysisConfig) -> str:
    """Hash what the seen-or-unseen flags depend on: the gold, the training sample and the word rule.

    Args:
        cfg: The analysis config.

    Returns:
        A SHA-256 hex digest.
    """
    sample_sources = cfg.train_sample.with_name(cfg.train_sample.name + ".sources.json")
    parts = [file_sha256(cfg.gold), file_sha256(sample_sources), WORD.pattern]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def presence_is_current(cfg: AnalysisConfig) -> bool:
    """Tell whether the flags file exists and was made from the current inputs.

    Args:
        cfg: The analysis config.

    Returns:
        True when the flags and their key file exist and the key matches.
    """
    key_file = cfg.lexeme_presence.with_name(cfg.lexeme_presence.name + ".key.json")
    if not cfg.lexeme_presence.exists() or not key_file.exists():
        return False
    return json.loads(key_file.read_text(encoding="utf-8")).get("cache_key") == presence_key(cfg)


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
    if force or not presence_is_current(cfg):
        found = find_forms_in_sample(cfg.train_sample, (segmentation.form for segmentation in gold), cfg.max_workers)
        save_presence(lexeme_presence(gold, found), cfg.lexeme_presence)
        key_file = cfg.lexeme_presence.with_name(cfg.lexeme_presence.name + ".key.json")
        key_file.write_text(json.dumps({"cache_key": presence_key(cfg)}), encoding="utf-8")
    presence = load_presence(cfg.lexeme_presence)

    # write the dataset statistics
    counts = load_form_counts(cfg.form_counts)
    save_table_rows(TABLES_DIR / "dataset-heldout-forms-statistics.csv", heldout_form_rows(gold, counts, presence))
    save_table_rows(TABLES_DIR / "dataset-heldout-forms-summary.csv", heldout_summary_rows(gold, presence))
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
    """Hash the gold, the scoring code and the shared metrics module, so an edit to any rescores.

    Args:
        cfg: The analysis config.

    Returns:
        A SHA-256 hex digest.
    """
    parts = [
        file_sha256(cfg.gold),
        file_sha256(Path(inspect.getsourcefile(morph_part_stats) or "")),
        *(inspect.getsource(f) for f in (score_tokenizer, cut_digest, value_digest)),
    ]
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
    the form (`valid`), the segment edit distance to the gold (`edit`), the
    number of tokens, the digest of the cut, stem and ending integrity
    (`stem_intact`, `ending_intact`, -1 where skipped) and the digest of the
    stem cut (`stem_cut`) of M2, and `<key>.json` with the `cache_key` of the
    inputs and Morph-Consistency on the manual forms.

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

    # cut per form
    spans = [tokenizer.encode_offsets(segmentation.form) for segmentation in _GOLD]
    arrays["cut"] = np.asarray(
        [cut_digest(form_spans, len(segmentation.form)) for form_spans, segmentation in zip(spans, _GOLD)],
        dtype=np.int64,
    )

    # stem and ending integrity and the stem cut per form (M2)
    parts = morph_part_stats(tokenizer, _GOLD)
    arrays["n_tokens"] = np.asarray(parts["n_tokens"], dtype=np.int16)
    arrays["stem_intact"] = np.asarray(parts["stem_intact"], dtype=np.int8)
    arrays["ending_intact"] = np.asarray(parts["ending_intact"], dtype=np.int8)
    arrays["stem_cut"] = np.asarray([value_digest(cut) for cut in parts["stem_cut"]], dtype=np.int64)

    # write the cache pair
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_dir / f"{key}.npz", **arrays)
    manual = [segmentation for segmentation in _GOLD if segmentation.verified]
    summary = {
        "key": key,
        "cache_key": cache_key(digest, tokenizers_root / key),
        "forms": len(_GOLD),
        "morph_consistency_manual": morph_consistency_over(tokenizer, manual),
    }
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
        score_tokenizer,
        todo,
        max_workers=cfg.max_workers,
        desc="score tokenizers",
        kwargs_for=lambda _key: settings,
        # workers read the gold from this process's globals
        start_method="fork",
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
            and ending integrity, paradigm consistency, tokens per form,
            Morph-Edit-Distance, the H4 readings beside the clause (weighted F1
            on multi-token forms, the weight on one-token forms), and boundary
            F1 and tokens per form on seen and on unseen lexemes, each
            reweighted to the word-class mix of all masked forms (Q2).
    """
    f1_top, f1_bottom = boundary_f1_ratio(scores, mask)
    ones = np.ones(f1_top.shape)
    ending = scores["ending_intact"][:, mask]
    ratios = {
        "boundary_f1": (f1_top, f1_bottom),
        "weighted_boundary_f1": (f1_top * forms.weights[mask], f1_bottom * forms.weights[mask]),
        "stem_integrity": (scores["stem_intact"][:, mask].astype(float), ones),
        "ending_integrity": (np.where(ending == 1, 1.0, 0.0), np.where(ending != SKIPPED, 1.0, 0.0)),
        "paradigm_consistency": paradigm_ratio(scores["stem_cut"][:, mask], units),
        "tokens_per_form": (scores["n_tokens"][:, mask].astype(float), ones),
        "morph_edit_distance": (scores["edit"][:, mask].astype(float), ones),
    }
    multi_token = scores["n_tokens"][:, mask] >= 2
    weight = np.broadcast_to(forms.weights[mask], multi_token.shape)
    ratios["weighted_boundary_f1_multi_token"] = (f1_top * weight * multi_token, f1_bottom * weight * multi_token)
    ratios["one_token_weight_share"] = (weight * ~multi_token, weight.copy())
    for name, group in (("seen", forms.seen[mask]), ("unseen", ~forms.seen[mask])):
        weight = class_mix_weights(forms.word_classes[mask], group)
        ratios[f"boundary_f1_{name}"] = (f1_top * weight, f1_bottom * weight)
        ratios[f"tokens_per_form_{name}"] = (
            scores["n_tokens"][:, mask] * weight,
            np.broadcast_to(weight, ones.shape).copy(),
        )
    return ratios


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
    return parse_sweep_run_key(key)[0]


def vocab_size_of(key: str) -> int:
    """Return the vocabulary size of a run key.

    Args:
        key: Run key, `<algorithm>-<vocab size>`.

    Returns:
        The vocabulary size.
    """
    return parse_sweep_run_key(key)[1]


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
            "f1_a": float(point[first]),
            "f1_b": float(point[second]),
            "difference": difference,
            "ci_low": low,
            "ci_high": high,
            "same_algorithm": "yes" if algorithm_of(keys[first]) == algorithm_of(keys[second]) else "no",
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


# ===============================
# Clause Readings (M4)
# ===============================


def save_table_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a table through the shared checked writer, creating its folder.

    Args:
        path: Destination `tables/<name>.csv`.
        rows: Rows sharing one key set.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    save_table(rows, path)


def slice_masks(forms: FormTable, tiled: np.ndarray) -> dict[str, np.ndarray]:
    """Name the slices every metric is bootstrapped on.

    Args:
        forms: The per-form table.
        tiled: `(forms,)` forms every tokenizer tiles.

    Returns:
        Slice name to its form mask: the manual forms the clauses read, all
            forms, and the manual forms of each main word class.
    """
    manual = tiled & forms.manual
    slices = {"manual forms": manual, "all forms": tiled}
    for word_class in ("noun", "adjective", "verb"):
        slices[f"manual {word_class}s"] = manual & (forms.word_classes == word_class)
    return slices


def bootstrap_slice(
    scores: dict[str, np.ndarray], forms: FormTable, mask: np.ndarray, cfg: AnalysisConfig
) -> tuple[dict[str, Result], dict[str, tuple[int, int]]]:
    """Bootstrap every metric over the lexemes of one slice.

    Args:
        scores: The stacked per-form scores.
        forms: The per-form table.
        mask: `(forms,)` the slice.
        cfg: The analysis config, for the draws.

    Returns:
        Metric name to its point value per tokenizer and its bootstrap
            values, and metric name to the forms and lexemes that enter its
            ratio for at least one tokenizer.
    """
    _, units = np.unique(forms.lexemes[mask], return_inverse=True)
    ratios = metric_ratios(scores, forms, mask, units)
    coverage = {}
    for name, (_numerator, denominator) in ratios.items():
        scored = (denominator > 0).any(axis=0)
        coverage[name] = (int(scored.sum()), len(np.unique(units[scored])))
    return bootstrap_ratios(ratios, units, cfg.n_resamples, cfg.seed), coverage


def coverage_rows(coverage: dict[str, dict[str, tuple[int, int]]]) -> list[dict[str, Any]]:
    """Table the forms and lexemes that enter each metric, per slice.

    Args:
        coverage: Slice name to metric name to its forms and lexemes.

    Returns:
        One row per slice and metric.
    """
    return [
        {"metric": METRIC_LABELS[metric], "slice": slice_name, "forms": forms, "lexemes": lexemes}
        for slice_name, metrics in coverage.items()
        for metric, (forms, lexemes) in metrics.items()
    ]


def fixed_size_tau(first: np.ndarray, second: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Kendall's tau over the pairs of tokenizers that share a vocabulary size, per row of values.

    The concordant minus the discordant pairs over all such pairs; a pair tied
    on either metric counts as neither.

    Args:
        first: `(rows, tokenizers)` values of one metric, a row per draw.
        second: `(rows, tokenizers)` values of the other.
        sizes: Vocabulary size per tokenizer.

    Returns:
        One tau per row.
    """
    pairs = [(a, b) for a in range(len(sizes)) for b in range(a + 1, len(sizes)) if sizes[a] == sizes[b]]
    left, right = np.asarray(pairs).T
    agree = np.sign(first[:, left] - first[:, right]) * np.sign(second[:, left] - second[:, right])
    return agree.sum(axis=1) / len(pairs)


def fixed_size_rows(keys: tuple[str, ...], metrics: dict[str, Result], ci_level: float) -> list[dict[str, Any]]:
    """Table each candidate's agreement with boundary F1 and tokens per form among tokenizers of one size.

    Read beside the clauses and set after the results were seen: the pooled
    tau of the clauses mixes the algorithms with the vocabulary sizes, and
    within an algorithm every candidate follows the size.

    Args:
        keys: Run keys, in table order.
        metrics: The manual slice's bootstrapped metrics.
        ci_level: Central mass of the interval.

    Returns:
        One row per candidate and reference.
    """
    sizes = np.asarray([vocab_size_of(key) for key in keys])
    pairs = sum(int(a == b) for i, a in enumerate(sizes) for b in sizes[i + 1 :])
    rows = []
    for clause, candidate in CLAUSE_METRICS.items():
        for reference in ("boundary_f1", "tokens_per_form"):
            (point_a, draws_a), (point_b, draws_b) = metrics[candidate], metrics[reference]
            point = float(fixed_size_tau(point_a[np.newaxis], point_b[np.newaxis], sizes)[0])
            low, high = st.percentile_ci(fixed_size_tau(draws_a, draws_b, sizes), ci_level)
            rows.append(
                {
                    "metric": METRIC_LABELS[candidate],
                    "clause": clause,
                    "reference": METRIC_LABELS[reference],
                    "pairs": pairs,
                    "tau": point,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return rows


def tie_count_rows(
    comparisons: list[tuple[int, int, float, float, float]], unpaired: int, margin: float
) -> list[dict[str, Any]]:
    """Table the comparisons boundary F1 leaves unseparated under each rule.

    Args:
        comparisons: The paired comparisons of the merged tokenizers.
        unpaired: The pairs whose two separate intervals overlap.
        margin: The tie margin.

    Returns:
        One row per rule.
    """
    return [
        {
            "rule": f"paired interval inside ±{margin:g} F1 (the tie rule)",
            "comparisons": len(comparisons),
            "tied": sum(is_tied(low, high, margin) for *_rest, low, high in comparisons),
        },
        {
            "rule": "paired interval contains zero",
            "comparisons": len(comparisons),
            "tied": sum(not is_separated(low, high) for *_rest, low, high in comparisons),
        },
        {"rule": "separate intervals overlap", "comparisons": len(comparisons), "tied": unpaired},
    ]


def metric_rows(keys: tuple[str, ...], results: dict[str, dict[str, Result]], ci_level: float) -> list[dict[str, Any]]:
    """Table every metric of every tokenizer on every slice, with its interval.

    Args:
        keys: Run keys, in table order.
        results: Slice name to its bootstrapped metrics.
        ci_level: Central mass of the interval.

    Returns:
        One row per tokenizer, slice and metric.
    """
    rows = []
    for slice_name, metrics in results.items():
        for metric, (point, draws) in metrics.items():
            for index, key in enumerate(keys):
                low, high = st.percentile_ci(draws[:, index], ci_level)
                rows.append(
                    {
                        "tokenizer": key,
                        "algorithm": algorithm_of(key),
                        "vocab_size": vocab_size_of(key),
                        "slice": slice_name,
                        "metric": METRIC_LABELS[metric],
                        "value": float(point[index]),
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    return rows


def separation_rows(
    keys: tuple[str, ...], tied: list[tuple[int, int]], metrics: dict[str, Result], ci_level: float
) -> list[dict[str, Any]]:
    """Read each tied comparison on boundary F1 and every candidate by the paired interval.

    Args:
        keys: Run keys, in table order.
        tied: The tied comparisons, as tokenizer index pairs.
        metrics: The manual slice's bootstrapped metrics.
        ci_level: Central mass of the interval.

    Returns:
        One row per tied comparison and metric, the difference being the
            first tokenizer minus the second.
    """
    rows = []
    for metric in STEP_METRICS:
        point, draws = metrics[metric]
        for first, second in tied:
            low, high = st.percentile_ci(draws[:, first] - draws[:, second], ci_level)
            rows.append(
                {
                    "comparison": f"{keys[first]} vs {keys[second]}",
                    "same_algorithm": "yes" if algorithm_of(keys[first]) == algorithm_of(keys[second]) else "no",
                    "metric": METRIC_LABELS[metric],
                    "difference": float(point[first] - point[second]),
                    "ci_low": low,
                    "ci_high": high,
                    "separated": "yes" if is_separated(low, high) else "no",
                }
            )
    return rows


def tau_distribution(first: Result, second: Result, members: list[int]) -> tuple[float, np.ndarray]:
    """Kendall's tau-b between two metrics over the compared tokenizers, at the point and per draw.

    Args:
        first: Point and bootstrap values of one metric.
        second: Point and bootstrap values of the other, on the same draws.
        members: The tokenizers compared, one per merged group.

    Returns:
        The point tau-b and one tau-b per draw.
    """
    point = float(kendalltau(first[0][members], second[0][members]).statistic)
    draws = np.asarray([kendalltau(a[members], b[members]).statistic for a, b in zip(first[1], second[1])])
    return point, draws


def morph_consistency_result(summaries: list[dict[str, Any]]) -> Result:
    """Wrap the point Morph-Consistency of each tokenizer, which has no bootstrap.

    Args:
        summaries: Each tokenizer's cached summary.

    Returns:
        The point values, and the same values as one constant draw.
    """
    point = np.asarray([summary["morph_consistency_manual"] for summary in summaries])
    return point, point[np.newaxis, :]


def rank_agreement_rows(metrics: dict[str, Result], members: list[int], ci_level: float) -> list[dict[str, Any]]:
    """Table Kendall's tau-b of every candidate against each reference metric.

    Args:
        metrics: The manual slice's metrics, Morph-Consistency included.
        members: The tokenizers compared, one per merged group.
        ci_level: Central mass of the interval.

    Returns:
        One row per candidate and reference; Morph-Consistency, a point
            estimate, gets no interval.
    """
    rows = []
    for clause, candidate in CLAUSE_METRICS.items():
        for reference in TAU_REFERENCES:
            point, draws = tau_distribution(metrics[candidate], metrics[reference], members)
            low, high = st.percentile_ci(draws, ci_level) if reference != "morph_consistency" else (None, None)
            rows.append(
                {
                    "metric": METRIC_LABELS[candidate],
                    "clause": clause,
                    "reference": METRIC_LABELS[reference],
                    "tokenizers": len(members),
                    "tau": point,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return rows


def bar_outcome(
    separated: int, needed: int, tau_f1: tuple[float, float], tau_tokens: tuple[float, float], bar: float
) -> str:
    """Read one tested clause by its rule (D4).

    Args:
        separated: Tied comparisons the candidate separates.
        needed: Separations the bar asks for.
        tau_f1: Interval of tau-b with boundary F1.
        tau_tokens: Interval of the absolute tau-b with tokens per form.
        bar: The tau-b ceiling.

    Returns:
        `confirmed`, `refuted` or `inconclusive`.
    """
    if separated < needed or tau_f1[0] >= bar or tau_tokens[0] >= bar:
        return "refuted"
    if tau_f1[1] < bar and tau_tokens[1] < bar:
        return "confirmed"
    return "inconclusive"


def clause_rows(
    separations: list[dict], metrics: dict[str, Result], members: list[int], n_tied: int, cfg: AnalysisConfig
) -> list[dict[str, Any]]:
    """Read H1 to H4: the share of tied comparisons separated and the two tau-b intervals.

    Args:
        separations: The rows of `separation_rows`.
        metrics: The manual slice's bootstrapped metrics.
        members: The tokenizers compared, one per merged group.
        n_tied: The tied comparisons.
        cfg: The analysis config, for the bars and the interval.

    Returns:
        Three `clause-readings.csv` rows per clause.
    """
    needed = math.ceil(cfg.separated_share * n_tied)
    rows = []
    for clause, candidate in CLAUSE_METRICS.items():
        separated = sum(row["separated"] == "yes" for row in separations if row["metric"] == METRIC_LABELS[candidate])
        f1_point, f1_draws = tau_distribution(metrics[candidate], metrics["boundary_f1"], members)
        tokens_point, tokens_draws = tau_distribution(metrics[candidate], metrics["tokens_per_form"], members)
        tau_f1 = st.percentile_ci(f1_draws, cfg.ci_level)
        tau_tokens = st.percentile_ci(np.abs(tokens_draws), cfg.ci_level)
        outcome = bar_outcome(separated, needed, tau_f1, tau_tokens, cfg.tau_bar)
        readings = [
            ("share of tied comparisons separated", separated / n_tied, (None, None), cfg.separated_share),
            ("tau-b with boundary F1", f1_point, tau_f1, cfg.tau_bar),
            ("absolute tau-b with tokens per form", abs(tokens_point), tau_tokens, cfg.tau_bar),
        ]
        for qualifier, value, (low, high), bar in readings:
            rows.append(
                {
                    "clause": clause,
                    "qualifier": qualifier,
                    "value": value,
                    "ci_low": low,
                    "ci_high": high,
                    "bar": bar,
                    "margin": None,
                    "outcome": outcome,
                }
            )
    return rows


def step_reading(low: float, high: float) -> str:
    """Name the direction of a vocabulary step by its paired interval (D6).

    Args:
        low: Lower bound of the interval of the larger size minus the smaller.
        high: Upper bound.

    Returns:
        `rises`, `falls` or `within its interval`.
    """
    if low > 0:
        return "rises"
    if high < 0:
        return "falls"
    return "within its interval"


def size_step_rows(keys: tuple[str, ...], metrics: dict[str, Result], ci_level: float) -> list[dict[str, Any]]:
    """Read each metric's change between neighbouring vocabulary sizes per algorithm (Q1).

    Args:
        keys: Run keys, sizes in increasing order within an algorithm.
        metrics: The manual slice's bootstrapped metrics.
        ci_level: Central mass of the interval.

    Returns:
        One row per metric, algorithm and step.
    """
    rows = []
    for metric in STEP_METRICS:
        point, draws = metrics[metric]
        for index in range(1, len(keys)):
            if algorithm_of(keys[index]) != algorithm_of(keys[index - 1]):
                continue
            low, high = st.percentile_ci(draws[:, index] - draws[:, index - 1], ci_level)
            rows.append(
                {
                    "metric": METRIC_LABELS[metric],
                    "algorithm": algorithm_of(keys[index]),
                    "step": f"{vocab_size_of(keys[index - 1])} to {vocab_size_of(keys[index])}",
                    "difference": float(point[index] - point[index - 1]),
                    "ci_low": low,
                    "ci_high": high,
                    "reading": step_reading(low, high),
                }
            )
    return rows


def unseen_gap_rows(keys: tuple[str, ...], metrics: dict[str, Result], ci_level: float) -> list[dict[str, Any]]:
    """Table each tokenizer's boundary F1 on seen minus unseen lexemes, with its paired interval (Q2).

    Args:
        keys: Run keys, in table order.
        metrics: The manual slice's bootstrapped metrics.
        ci_level: Central mass of the interval.

    Returns:
        One row per tokenizer, largest gap first.
    """
    seen_point, seen_draws = metrics["boundary_f1_seen"]
    unseen_point, unseen_draws = metrics["boundary_f1_unseen"]
    rows = []
    for index, key in enumerate(keys):
        low, high = st.percentile_ci(seen_draws[:, index] - unseen_draws[:, index], ci_level)
        rows.append(
            {
                "tokenizer": key,
                "algorithm": algorithm_of(key),
                "morpheme_table": "yes" if algorithm_of(key) in TABLE_ALGORITHMS else "no",
                "f1_seen": float(seen_point[index]),
                "f1_unseen": float(unseen_point[index]),
                "gap": float(seen_point[index] - unseen_point[index]),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return sorted(rows, key=lambda row: -row["gap"])


def measured_rows(gaps: list[dict]) -> list[dict[str, Any]]:
    """Write the clause-readings rows of the two measured clauses.

    Q2 gets one row per tokenizer; Q1 is read in its own table, so it gets one
    row with no numbers.

    Args:
        gaps: The rows of `unseen_gap_rows`.

    Returns:
        The `clause-readings.csv` rows of Q1 and Q2.
    """
    rows = [
        {
            "clause": "Q2",
            "qualifier": gap["tokenizer"],
            "value": gap["gap"],
            "ci_low": gap["ci_low"],
            "ci_high": gap["ci_high"],
            "bar": None,
            "margin": None,
            "outcome": "answered",
        }
        for gap in gaps
    ]
    rows.append(
        {
            "clause": "Q1",
            "qualifier": "",
            "value": None,
            "ci_low": None,
            "ci_high": None,
            "bar": None,
            "margin": None,
            "outcome": "answered",
        }
    )
    return rows


def audit_rows(
    cfg: AnalysisConfig, forms: FormTable, gold: list[MorphemeSegmentation], unseen_lexemes: int
) -> list[dict[str, Any]]:
    """Count what the critique checks for leakage and thin cells.

    Args:
        cfg: The analysis config, for the lexeme split.
        forms: The per-form table.
        gold: The held-out forms.
        unseen_lexemes: Manual lexemes in the unseen slice, the thinnest cell.

    Returns:
        The audit rows in the order tables.md gives.
    """
    table_forms = split_lexemes(cfg.inflection, cfg.heldout_lexeme_share).table_forms
    shared = sum(segmentation.form in table_forms for segmentation in gold)
    return [
        {
            "check": "rows shared between splits",
            "count": shared,
            "expected": 0,
            "note": "held-out forms in the morpheme table",
        },
        {
            "check": "fewest rows per cell",
            "count": unseen_lexemes,
            "expected": None,
            "note": "manual lexemes unseen in the training sample, the Q2 slice",
        },
        {"check": "fewest seeds per configuration", "count": None, "expected": None, "note": "analysis-only"},
        {"check": "tracked runs", "count": None, "expected": None, "note": "analysis-only"},
        {"check": "scratch runs", "count": None, "expected": None, "note": "analysis-only"},
    ]


def candidate_curve_rows(metric_table: list[dict]) -> list[dict[str, Any]]:
    """Keep the manual-forms values of the candidates and tokens per form, for the Q1 figure.

    Args:
        metric_table: The rows of `metric_rows`.

    Returns:
        The rows of the four candidates and tokens per form on the manual forms.
    """
    keep = {METRIC_LABELS[metric] for metric in (*CLAUSE_METRICS.values(), "tokens_per_form")}
    return [
        {key: row[key] for key in ("tokenizer", "algorithm", "vocab_size", "metric", "value", "ci_low", "ci_high")}
        for row in metric_table
        if row["slice"] == "manual forms" and row["metric"] in keep
    ]


# ===============================
# Figures
# ===============================

# the record's names of the algorithms, for legends
ALGORITHM_LABELS = {
    "bpe": "BPE",
    "charbpe": "character BPE",
    "wordpiece": "WordPiece",
    "unigram": "Unigram",
    "morphbpe": "MorphBPE",
    "morphpiece": "MorphPiece",
}
# one marker per algorithm, so two lines that coincide still show two shapes
ALGORITHM_MARKERS = {
    "bpe": LINE_MARKER.CIRCLE,
    "charbpe": LINE_MARKER.SQUARE,
    "wordpiece": LINE_MARKER.TRIANGLE,
    "unigram": LINE_MARKER.DIAMOND,
    "morphbpe": LINE_MARKER.TRIANGLE_DOWN,
    "morphpiece": LINE_MARKER.PENTAGON,
}
# the reference metrics the decision figure draws for each candidate
DECISION_REFERENCES = ("boundary F1", "tokens per form")
# per curve panel, the metric, the key of its better direction, its title and its unit; the control first
CURVE_PANELS = (
    ("tokens_per_form", "tokens_per_form", "Tokens per form (control)", "Tokens per form\n(count, {} is better)"),
    ("paradigm_consistency", "paradigm_consistency", "Paradigm consistency", "Share of forms\n({} is better)"),
    ("stem_integrity", "stem_integrity", "Stem integrity", "Share of forms\n({} is better)"),
    ("ending_integrity", "ending_integrity", "Ending integrity", "Share of forms\n({} is better)"),
    ("weighted_boundary_f1", "morph_score_f1", "Weighted boundary F1", "F1\n({} is better)"),
)
# the legend above the axes, clear of the tick labels and the axis title
LEGEND_ABOVE = LEGEND_LOCATION.OUTSIDE_TOP
# the tick step of the decision figure's tau axis
TAU_TICK_STEP = 0.5
# room left and right of the first and last vocabulary size
VOCAB_AXIS_PAD = 0.25


def tokenizer_label(key: str) -> str:
    """Name a tokenizer as the record does, such as "Unigram 128k".

    Args:
        key: Run key, `<algorithm>-<vocab size>`.

    Returns:
        The algorithm's name and the size in thousands.
    """
    algorithm, size = parse_sweep_run_key(key)
    return f"{ALGORITHM_LABELS[algorithm]} {size // 1000}k"


def read_table(path: Path) -> list[dict[str, Any]]:
    """Read a committed table, turning numeric cells into numbers and empty cells into None.

    Args:
        path: The CSV file.

    Returns:
        One dict per row.
    """

    def parse(cell: str) -> Any:
        if cell == "":
            return None
        try:
            return int(cell)
        except ValueError:
            try:
                return float(cell)
            except ValueError:
                return cell

    with open(path, encoding="utf-8", newline="") as handle:
        return [{key: parse(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def decision_figure(rows: list[dict[str, Any]], bar: float, ci_level: float) -> Any:
    """Draw each candidate's Kendall's tau-b with boundary F1 and with tokens per form, against the bar.

    Args:
        rows: The rows of `rank_agreement_rows`.
        bar: The tau-b ceiling of D4.
        ci_level: Central mass of the intervals, for the value column's title.

    Returns:
        The datachart figure.
    """
    # one block per candidate, one row per reference metric
    records = [
        {
            "label": f"with {row['reference']}, {row['clause']}",
            "estimate": row["tau"],
            "low": row["ci_low"],
            "high": row["ci_high"],
            "group": f"{row['clause']} {row['metric']}",
        }
        for row in rows
        if row["reference"] in DECISION_REFERENCES
    ]
    bars = [
        {"x": bar, "label": f"bar, {bar:g}", "style": {"plot_vline_style": LINE_STYLE.DASHED}},
        {"x": -bar, "label": f"bar for tokens per form, −{bar:g}", "style": {"plot_vline_style": LINE_STYLE.DOTTED}},
    ]
    figure = ForestChart(
        records,
        vlines=bars,
        title="Rank agreement of candidates",
        xlabel=f"Kendall's τ-b over the {rows[0]['tokenizers']} tokenizers (rank correlation)",
        ylabel="Candidate metric and reference",
        xmin=-1,
        xmax=1,
        figsize=FULL_WIDTH,
        show_grid=SHOW_GRID.X,
        show_values=True,
        values_title=f"τ-b [{ci_level:.0%} CI]",
        value_format="{x:.2f}",
        show_legend=True,
        legend={"location": LEGEND_ABOVE, "ncols": len(bars)},
    )
    # the value column narrows the axis, so ticks every half unit stay apart
    figure.axes[0].xaxis.set_major_locator(MultipleLocator(TAU_TICK_STEP))
    return figure


def candidate_curves_figure(rows: list[dict[str, Any]]) -> Any:
    """Draw each candidate and tokens per form against vocabulary size, one line per algorithm (Q1).

    Args:
        rows: The rows of `candidate_curve_rows`.

    Returns:
        The datachart grid.
    """
    algorithms = list(dict.fromkeys(row["algorithm"] for row in rows))
    sizes = sorted({row["vocab_size"] for row in rows})
    charts = []
    for key, direction_key, panel_title, unit_template in CURVE_PANELS:
        metric = METRIC_LABELS[key]
        unit = unit_template.format(METRIC_DIRECTIONS[direction_key])
        lines = [
            [
                {
                    "x": sizes.index(row["vocab_size"]),
                    "y": row["value"],
                    "yerr": half_width(row["value"], row["ci_low"], row["ci_high"]),
                }
                for row in rows
                if row["metric"] == metric and row["algorithm"] == algorithm
            ]
            for algorithm in algorithms
        ]
        charts.append(
            LineChart(
                lines,
                subtitle=[ALGORITHM_LABELS[algorithm] for algorithm in algorithms],
                style=[{"plot_line_marker": ALGORITHM_MARKERS[algorithm]} for algorithm in algorithms],
                show_yerr=True,
                title=panel_title,
                xlabel="Vocabulary size",
                ylabel=unit,
                xticks=list(range(len(sizes))),
                xticklabels=[f"{size // 1000}k" for size in sizes],
                xmin=-VOCAB_AXIS_PAD,
                xmax=len(sizes) - 1 + VOCAB_AXIS_PAD,
                show_grid=SHOW_GRID.Y,
            )
        )
    legend = {"location": LEGEND_LOCATION.OUTSIDE_BOTTOM, "ncols": len(algorithms)}
    return Grid(
        charts, max_cols=3, title="Metrics against vocabulary size", figsize=FULL_WIDTH, show_legend=True, legend=legend
    )


def unseen_gap_figure(rows: list[dict[str, Any]], merged: set[str]) -> Any:
    """Draw each tokenizer's seen-minus-unseen gap with its interval, one panel per kind of training (Q2).

    Args:
        rows: The rows of `unseen_gap_rows`.
        merged: Tokenizers compared as another one (D7), left out since their rows repeat it.

    Returns:
        The datachart figure.
    """
    panels = {"no": "Trained without a morpheme table", "yes": "Trained on the morpheme table"}
    records = [
        [
            {
                "label": tokenizer_label(row["tokenizer"]),
                "estimate": row["gap"],
                "low": row["ci_low"],
                "high": row["ci_high"],
            }
            for row in rows
            if row["morpheme_table"] == flag and row["tokenizer"] not in merged
        ]
        for flag in panels
    ]
    return ForestChart(
        records,
        subplots=True,
        max_cols=len(panels),
        sharex=True,
        subtitle=list(panels.values()),
        sort=SORT.DESCENDING,
        vlines=[{"x": 0, "style": {"plot_vline_style": LINE_STYLE.DOTTED}}],
        title="Seen-minus-unseen gap",
        xlabel="Boundary F1 on seen minus unseen lexemes",
        ylabel="Tokenizer",
        figsize=FULL_WIDTH,
        show_grid=SHOW_GRID.X,
    )


def draw_figures(cfg: AnalysisConfig) -> list[Path]:
    """Draw every figure from the committed tables.

    Args:
        cfg: The analysis config, for the bar.

    Returns:
        The figures written.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rank = read_table(TABLES_DIR / "rank-agreement-by-metric.csv")
    merged = {
        row["tokenizer"]
        for row in read_table(TABLES_DIR / "scoping-merged-tokenizers.csv")
        if row["tokenizer"] != row["compared_as"]
    }
    figures = {
        "rank-agreement-by-metric.svg": (
            lambda: decision_figure(rank, cfg.tau_bar, cfg.ci_level),
            Claim("H1", "Kendall's τ-b", threshold=cfg.tau_bar),
        ),
        "candidate-metrics-by-vocab.svg": (
            lambda: candidate_curves_figure(read_table(TABLES_DIR / "candidate-metrics-by-vocab.csv")),
            Claim("Q1", "candidate metrics against vocabulary size"),
        ),
        "unseen-gap-by-tokenizer.svg": (
            lambda: unseen_gap_figure(read_table(TABLES_DIR / "unseen-gap-by-tokenizer.csv"), merged),
            Claim("Q2", "seen-minus-unseen gap"),
        ),
    }
    written = []
    for name, (build, claim) in figures.items():
        save_figure(build, FIGURES_DIR / name, claim=claim, width="full-width")
        written.append(FIGURES_DIR / name)
    return written


# ===============================
# Main
# ===============================


def build_scores(cfg: AnalysisConfig, force: bool) -> None:
    """Score every tokenizer, read the clauses and write the tables.

    Args:
        cfg: The analysis config.
        force: Rescore tokenizers already cached.
    """
    # check the data step ran on the current inputs, before the scoring time is spent
    if not presence_is_current(cfg):
        raise RuntimeError(f"seen-lexeme flags missing or stale at {cfg.lexeme_presence}: run `analysis.py data` first")

    # load the gold and score the tokenizers
    _GOLD[:] = list(load_lexicon(cfg.gold).by_form.values())
    score_all(cfg, force)
    scores = load_scores(cfg.keys, cfg.scores_cache, len(_GOLD))
    summaries = [json.loads((cfg.scores_cache / f"{key}.json").read_text(encoding="utf-8")) for key in cfg.keys]

    # bootstrap every metric on every slice of the forms every tokenizer tiles
    tiled = scores["valid"].all(axis=0).astype(bool)
    forms = form_table(_GOLD, load_form_counts(cfg.form_counts), load_presence(cfg.lexeme_presence))
    slices = slice_masks(forms, tiled)
    results: dict[str, dict[str, Result]] = {}
    coverage: dict[str, dict[str, tuple[int, int]]] = {}
    for name, mask in tqdm(slices.items(), desc="bootstrap"):
        results[name], coverage[name] = bootstrap_slice(scores, forms, mask, cfg)
    manual = results["manual forms"]
    manual["morph_consistency"] = morph_consistency_result(summaries)

    # merge the tokenizers that cut alike and fix the tied comparisons (M5)
    groups = merge_alike(scores["cut"][:, slices["manual forms"]], cfg.alike_share)
    members = [group[0] for group in groups]
    point, draws = manual["boundary_f1"]
    comparisons = paired_comparisons(point, draws, members, cfg.ci_level)
    tied = [(first, second) for first, second, _diff, low, high in comparisons if is_tied(low, high, cfg.tie_margin)]
    ties = tie_count_rows(comparisons, unpaired_ties(draws, members, cfg.ci_level), cfg.tie_margin)
    logger.info("Tied comparisons: %s; merged groups: %d", ties, sum(len(group) > 1 for group in groups))

    # read the clauses (M4)
    separations = separation_rows(cfg.keys, tied, manual, cfg.ci_level)
    gaps = unseen_gap_rows(cfg.keys, manual, cfg.ci_level)
    unseen = len(np.unique(forms.lexemes[slices["manual forms"] & ~forms.seen]))

    # write the tables
    save_table_rows(TABLES_DIR / "scoping-tied-pairs.csv", tied_pair_rows(cfg.keys, point, comparisons, cfg.tie_margin))
    save_table_rows(TABLES_DIR / "scoping-merged-tokenizers.csv", merged_group_rows(cfg.keys, groups))
    save_table_rows(
        TABLES_DIR / "clause-readings.csv",
        clause_rows(separations, manual, members, len(tied), cfg) + measured_rows(gaps),
    )
    save_table_rows(TABLES_DIR / "separation-by-tied-comparison.csv", separations)
    save_table_rows(TABLES_DIR / "rank-agreement-by-metric.csv", rank_agreement_rows(manual, members, cfg.ci_level))
    save_table_rows(TABLES_DIR / "fixed-size-agreement-by-metric.csv", fixed_size_rows(cfg.keys, manual, cfg.ci_level))
    save_table_rows(TABLES_DIR / "tie-count-by-rule.csv", ties)
    save_table_rows(TABLES_DIR / "forms-scored-by-metric.csv", coverage_rows(coverage))
    save_table_rows(TABLES_DIR / "size-step-by-metric.csv", size_step_rows(cfg.keys, manual, cfg.ci_level))
    save_table_rows(TABLES_DIR / "unseen-gap-by-tokenizer.csv", gaps)
    metric_table = metric_rows(cfg.keys, results, cfg.ci_level)
    save_table_rows(TABLES_DIR / "metrics-by-tokenizer.csv", metric_table)
    save_table_rows(TABLES_DIR / "candidate-metrics-by-vocab.csv", candidate_curve_rows(metric_table))
    save_table_rows(TABLES_DIR / "audit-count-by-check.csv", audit_rows(cfg, forms, _GOLD, unseen))

    # draw the figures from the tables just written
    draw_figures(cfg)


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The step and its options.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    data = steps.add_parser("data", help="flag each held-out lexeme as seen or unseen and table the held-out forms")
    data.add_argument("--force", action="store_true", help="search the training sample again")
    steps.add_parser("figures", help="redraw the figures from the committed tables")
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
    elif args.step == "figures":
        for path in draw_figures(cfg):
            logger.info("wrote %s", path)
    elif args.step == "scores":
        build_scores(cfg, args.force)


if __name__ == "__main__":
    main()
