"""Turn the curated corpus and the judge verdicts into the record's tables.

The first pass restates the earlier audit's per-source baseline from the shared
corpus rebuilt at main's settings (D5). The audit's build counted five sources
twice and kept two sources that are now skipped as copies of others, so its
funnel cannot serve as the starting point for tuning. Every count here comes
from the stage sentinels and the statistics stage; the one stage without a
per-source sentinel, exact dedup, is counted once from its output and cached
under `interim/`.

The second pass scores each content filter on judged documents it dropped:
the share that is the filter's own target (D1) and, for the spam, quality and
repetition filters, the share that is bad text at the lenient bar. Rates are
read pooled over sources and per source, and called against the record's
bars (D2). By default it reads the earlier audit's sample and verdicts, the
evidence thresholds are tuned on (D3).

The third pass reads a candidate build, the corpus rebuilt with every source on
its route (M1), beside the baseline: how much of each source survives, which
stage gained or lost it, and whether the corpus and every domain still clear
the volume targets (D4).

Run it with:

    uv run --group corpus --group analysis python experiments/programmes/slovene-training-data/2026-10-20-curation-thresholds-slovenian/analysis.py

`--figures-only` redraws the figures from the committed tables alone, without
the builds, as the full run does once its tables are written.
"""

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, NamedTuple

import yaml
from datatrove.data import Document
from datatrove.pipeline.filters import GopherRepetitionFilter
from datatrove.utils.typeshelper import Languages
from tqdm import tqdm

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))
from create_assets import FULL_WIDTH, ONE_COLUMN, Claim, save_figure  # noqa: E402  — path set above

from slm4ie.data.curate.config import (  # noqa: E402
    effective_stage_config,
    load_curate_config,
    lock_path_for,
    resolve_profiles,
)
from slm4ie.data.curate.lineage import read_sentinel  # noqa: E402
from slm4ie.data.curate.resources.stopwords import load_stopwords  # noqa: E402
from slm4ie.data.curate.stages.quality import LetterShareGopherQualityFilter, _build_quality_config  # noqa: E402
from slm4ie.data.curate.stages.repetition import _build_repetition_config  # noqa: E402
from slm4ie.utils.stats import cohen_kappa, wilson  # noqa: E402

# no tqdm monitor thread: forking a threaded parent after a bar can deadlock
tqdm.monitor_interval = 0

# ===============================
# Defaults
# ===============================

#: Where this experiment's derived data lives, relative to the repository root.
DATA_ROOT = Path("data/experiments/data/curation-thresholds-slovenian")

#: The fresh draw from the frozen build (D10), the sample the findings are judged on.
FRESH_SAMPLE = DATA_ROOT / "interim" / "sample.jsonl"

#: Where the committed tables go, beside this script.
TABLES_DIR = Path(__file__).resolve().parent / "tables"

#: Where the committed figures go, beside this script.
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: The earlier audit's tables, read for its build's per-source funnel.
AUDIT_TABLES = Path(__file__).resolve().parents[1] / "2026-09-30-curation-quality-slovenian" / "tables"

#: The stage folders that keep one sentinel per source, in pipeline order.
SCOPED_STAGES: tuple[str, ...] = ("00_convert", "01_language", "02_spam", "03_quality", "04_repetition")

#: The corpus-wide stage whose per-source output has to be counted.
COUNTED_STAGE = "05_exact_dedup"

#: A filter whose rules are read one by one.
StageFilter = LetterShareGopherQualityFilter | GopherRepetitionFilter

#: The stage folder each rule-based filter reads, holding every document that reaches it.
FILTER_INPUTS = {"quality": "02_spam", "repetition": "03_quality"}

#: Rows per filter the run prints from the rule breakdown.
PRINTED_RULE_ROWS = 5

#: Shards read at once by default.
DEFAULT_WORKERS = 30

#: Colour of the stacked bar for documents kept; the palette holds six colours.
KEPT_BAR_COLOR = "#b8b8b8"

#: Right end of the routes figure's retention axis, a little past 1 so a dot at 0.99 is drawn whole.
ROUTES_AXIS_MAX = 1.03

#: Salt that fixes the SVG clip-path ids.
SVG_HASH_SALT = "curation-thresholds-slovenian"

#: Document ids shown when kept documents have no verdict.
SHOWN_UNJUDGED = 5

#: A document's id in a shard line, compact (datatrove) or spaced (convert), escapes kept.
ID_PATTERN = re.compile(r'"id":\s*"((?:[^"\\]|\\.)*)"')

#: Version of the text-fetch cache layout; bump it when the lookup changes.
FETCH_FORMAT = 2

#: The quality setting behind each drop reason; setting it to 0 switches that rule off.
REASON_SETTINGS = {
    "gopher_short_doc": "min_doc_words",
    "gopher_long_doc": "max_doc_words",
    "gopher_below_avg_threshold": "min_avg_word_length",
    "gopher_above_avg_threshold": "max_avg_word_length",
    "gopher_too_many_hashes": "max_symbol_word_ratio",
    "gopher_too_many_ellipsis": "max_symbol_word_ratio",
    "gopher_too_many_bullets": "max_bullet_lines_ratio",
    "gopher_too_many_end_ellipsis": "max_ellipsis_lines_ratio",
    "gopher_below_alpha_threshold": "max_non_alpha_words_ratio",
    "gopher_enough_stop_words": "min_stop_words",
}

#: The medical source, whose exact-dedup drops are traced to where their copies come from (F6).
MEDICAL_SOURCE = "povejmo_vemo_med"

#: The origins a document at exact dedup can have, as the copy-origin table names them.
SAME_RECORD_DROP = "dropped: same text under the same text id"
OTHER_RECORD_DROP = "dropped: same text under another text id"
OTHER_SOURCE_DROP = "dropped: no copy kept in the source"
FIRST_TEXT_KEPT = "kept: one text per record"
SECOND_TEXT_KEPT = "kept: a second text of a kept record"

#: The corpus-wide stages after exact dedup, each with one sentinel for the whole corpus.
CORPUS_STAGES: tuple[str, ...] = ("06_sentence_dedup", "07_statistics")

#: The stages that drop documents, named as in the record.
DROP_STAGES: tuple[str, ...] = ("language", "spam", "quality", "repetition", "exact_dedup", "sentence_dedup")

#: Subword tokens per word until the project tokenizer exists (GLOSSARY: estimated tokens).
TOKENS_PER_WORD = 2

#: KPI 3, estimated tokens the whole corpus must exceed.
KPI3_TOKENS = 5_000_000_000

#: KPI 4, estimated tokens each domain must exceed.
KPI4_TOKENS = 500_000

#: The candidate build's config; its stem names the tables and figures read from that build.
ROUTES_CONFIG = Path(__file__).resolve().parent / "configs" / "curation-routes.yaml"

#: Each route's name in the record's words, for figure labels.
ROUTE_NAMES = {"raw_crawl": "raw crawl", "curated_prose": "curated prose", "medical_academic": "medical, academic"}

#: The earlier audit's derived data: its judged sample and frozen verdicts.
AUDIT_DATA = Path("data/experiments/data/curation-quality-slovenian")

#: The looser build's config (D16), whose third draw (D13) is judged with the calibration documents.
LOOSENED_CONFIG = Path(__file__).resolve().parent / "configs" / "curation-routes-loosened.yaml"

#: The third draw from the looser build, limited to the filters its settings change (D13).
LOOSENED_SAMPLE = DATA_ROOT / "interim" / "sample-loosened.jsonl"

#: Sonnet 5's verdicts on the third draw with the calibration documents spread through it (D11).
LOOSENED_VERDICTS = DATA_ROOT / "interim" / "verdicts-loosened-sonnet.jsonl"

#: The person's calibration labels, re-judged in the fresh draw's run so the gate reads on it (D3).
CALIBRATION_LABELS = AUDIT_DATA / "final" / "human-labels-calibration.jsonl"

#: Text shapes that are bad whatever the coherence score says.
BAD_TEXT_TYPES = frozenset({"garbage", "boilerplate"})

#: What each content filter is built to remove, as a test on one verdict (D1).
TARGETS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "language": lambda verdict: verdict.get("language", "sl") != "sl",
    "spam": lambda verdict: bool(verdict["adult_or_spam"]),
    "quality": lambda verdict: verdict["coherence"] <= 2 or verdict["text_type"] == "garbage",
    "repetition": lambda verdict: verdict["text_type"] in BAD_TEXT_TYPES,
}

#: Filters also scored on bad text; whether text is Slovene says nothing of its quality (D1).
BAD_TEXT_STAGES = frozenset({"spam", "quality", "repetition"})

#: Judged drops a source needs before its own rate is read (D2).
MIN_SOURCE_DROPS = 20

#: A rate at or above this holds (D2).
CONFIRM_RATE = 0.6

#: A rate below this fails; between the two bars it is open (D2).
REFUTE_RATE = 0.5

#: Sonnet 5's verdicts on the fresh draw with the calibration documents spread through it (D11).
FRESH_VERDICTS = DATA_ROOT / "interim" / "verdicts-fresh-sonnet.jsonl"

#: Judge-person kappa at the lenient bar the findings need on their own run (D3).
GATE_KAPPA = 0.6

#: The filter and the rate each target clause reads; H5 reads bad text instead (Predictions).
TARGET_CLAUSES = {"H1": "language", "H2": "spam", "H3": "quality", "H4": "repetition"}

#: Share of a filter's drops on a source that must be bad text for it to stay on (D12, one good per bad).
KEEP_BAD_SHARE = 0.5

#: Standard normal quantile of a two-sided 95% interval.
INTERVAL_Z = 1.96

#: The setting changes tried on each route (M10).
SETTING_CHANGES = Path(__file__).resolve().parent / "configs" / "tuning-filter-settings.yaml"

#: The variant that applies every change of a route at once, tried where a route has several.
ALL_CHANGES = "all changes together"

#: The stage whose kept documents stand for a build's kept corpus: the last one all three draws sample.
KEPT_STAGE = "repetition"

#: How far a build's residual bad rate may rise above the baseline's and still answer yes (D17).
MAX_BAD_RATE_RISE = 0.02

#: The build every residual bad rate is compared against (D17).
BASELINE_BUILD = "baseline"

#: F12's figure, which reads Q1's rise against the two-point bar; its data table shares the name.
RESIDUAL_FIGURE = "residual-bad-rate-rise-by-build"
RESIDUAL_QUANTITY = "rise in volume-weighted residual bad rate"

#: Half-width of the band of retention changes read as unchanged between two builds (F1).
UNCHANGED_RETENTION = 0.03


# ===============================
# Helper functions
# ===============================


class FilterRescue(NamedTuple):
    """What one filter drops on one source and how much of it a setting variant keeps."""

    dropped: int
    judged: int
    kept: int
    bad: int


def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write rows as a CSV with the first row's keys as the header.

    Args:
        path: Destination file.
        rows: Rows sharing one set of keys.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV written by this script or the earlier audit's.

    Args:
        path: File to read.

    Returns:
        One dict per row.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_access(datasets_config: Path) -> dict[str, str]:
    """Read whether each source may be redistributed.

    Args:
        datasets_config: `configs/data/datasets.yaml`.

    Returns:
        `open` or `gated` per source.
    """
    catalog = yaml.safe_load(datasets_config.read_text(encoding="utf-8"))
    return {key: entry.get("access", "open") for key, entry in catalog["datasets"].items() if "extract" in entry}


def scoped_counts(pretrain_dir: Path) -> tuple[dict[str, dict[str, int]], set[str]]:
    """Read each source's document count after every per-source stage.

    A stage must read exactly what the stage before it wrote for the same
    source. The earlier audit's build broke that for five sources, because
    stale output files sat beside fresh ones, and its counts were inflated.

    Args:
        pretrain_dir: The curation `output_dir`.

    Returns:
        Documents out per source and stage folder, and the commits the
        sentinels were built at.

    Raises:
        ValueError: If a stage read a different count than its predecessor wrote.
    """
    # read each sentinel and check it against the stage before
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    commits: set[str] = set()
    for previous, stage in zip((None, *SCOPED_STAGES), SCOPED_STAGES):
        for path in sorted((pretrain_dir / stage).glob("*/.complete")):
            sentinel = json.loads(path.read_text(encoding="utf-8"))
            source = path.parent.name
            if previous and sentinel["records_in"] != counts[source].get(previous):
                raise ValueError(
                    f"{stage}/{source} read {sentinel['records_in']} documents, "
                    f"{previous} wrote {counts[source].get(previous)}"
                )
            counts[source][stage] = sentinel["records_out"]
            commits.add((sentinel.get("info") or {}).get("git_commit", "unknown"))
    return counts, commits


def funnel_rows(pretrain_dir: Path, exact_counts: dict[str, int], access: dict[str, str]) -> list[dict[str, Any]]:
    """Report how many documents each source holds after every stage.

    Args:
        pretrain_dir: The curation `output_dir`.
        exact_counts: Documents per source after exact dedup.
        access: `open` or `gated` per source.

    Returns:
        One row per source, least retained first, with a totals row last.

    Raises:
        FileNotFoundError: If the statistics stage has not run.
    """
    stats_dir = pretrain_dir / "07_statistics" / "per_dataset"
    if not stats_dir.is_dir():
        raise FileNotFoundError(f"no corpus statistics at {stats_dir}; run the statistics stage first")

    # read the per-stage counts and the final statistics
    counts, _ = scoped_counts(pretrain_dir)
    final = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in stats_dir.glob("*.json")}

    # build one row per source
    rows: list[dict[str, Any]] = []
    for source in sorted(final):
        stages = counts[source]
        row: dict[str, Any] = {
            "source": source,
            "domain": final[source]["domain"],
            "access": access.get(source, "open"),
        }
        row.update({stage[3:]: stages[stage] for stage in SCOPED_STAGES})
        row["exact_dedup"] = exact_counts[source]
        row["final"] = final[source]["doc_count"]
        row["final_words"] = final[source]["word_count"]
        row["tokens_estimated"] = TOKENS_PER_WORD * final[source]["word_count"]
        row["retained"] = round(row["final"] / row["convert"], 4)
        rows.append(row)
    rows.sort(key=lambda row: row["retained"])

    # add the totals row
    total: dict[str, Any] = {"source": "TOTAL", "domain": "", "access": ""}
    for key in (*(stage[3:] for stage in SCOPED_STAGES), "exact_dedup", "final", "final_words", "tokens_estimated"):
        total[key] = sum(row[key] for row in rows)
    total["retained"] = round(total["final"] / total["convert"], 4)
    rows.append(total)
    return rows


def loss_shares(row: dict[str, Any]) -> dict[str, float]:
    """Share of one source's converted documents that each drop stage removed, unrounded.

    Args:
        row: One source's row from `funnel_rows`.

    Returns:
        The share per stage in `DROP_STAGES`.
    """
    shares: dict[str, float] = {}
    previous = row["convert"]
    for stage in DROP_STAGES:
        current = row["final"] if stage == "sentence_dedup" else row[stage]
        shares[stage] = (previous - current) / row["convert"]
        previous = current
    return shares


def loss_rows(funnel: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split each source's converted documents by the stage that dropped them.

    Args:
        funnel: Rows from `funnel_rows`.

    Returns:
        One row per source, in the funnel's order, with one share per stage and
        the share kept, summing to one.
    """
    return [
        {
            "source": row["source"],
            **{stage: round(share, 4) for stage, share in loss_shares(row).items()},
            "kept": row["retained"],
        }
        for row in funnel
        if row["source"] != "TOTAL"
    ]


def build_comparison_rows(funnel: list[dict[str, Any]], audit_funnel: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Set each source's retention in the rebuilt corpus beside the audit's build.

    A source the audit's build doubled kept its true converted count, so its
    retention there is still final over converted; what moved is how much of it
    the later stages let through.

    Args:
        funnel: Rows from `funnel_rows`.
        audit_funnel: The earlier audit's `source-funnel.csv`.

    Returns:
        One row per source in either build, the largest change first; a source
        missing from one build has blanks there.
    """
    rebuilt = {row["source"]: row for row in funnel if row["source"] != "TOTAL"}
    audit = {row["source"]: row for row in audit_funnel if row["source"] != "TOTAL"}
    rows: list[dict[str, Any]] = []
    for source in sorted(set(rebuilt) | set(audit)):
        before, after = audit.get(source), rebuilt.get(source)
        retained_audit = float(before["retained"]) if before else ""
        retained_rebuild = after["retained"] if after else ""
        rows.append(
            {
                "source": source,
                "domain": (after or before)["domain"],
                "doubled_in_audit": bool(before) and before["duplicated_input"] == "True",
                "retained_audit": retained_audit,
                "retained_rebuild": retained_rebuild,
                "change": round(retained_rebuild - retained_audit, 4) if before and after else "",
                "words_audit": int(before["final_words"]) if before else "",
                "words_rebuild": after["final_words"] if after else "",
            }
        )
    rows.sort(key=lambda row: -abs(row["change"]) if row["change"] != "" else 1)
    return rows


def domain_token_rows(
    funnel: list[dict[str, Any]], earlier_funnel: list[dict[str, Any]], earlier: str = "audit"
) -> list[dict[str, Any]]:
    """Total the finished corpus per domain in estimated tokens, against the KPIs.

    Domains are the labels each source declares (D4). Each domain is held to
    KPI 4 and the whole corpus to KPI 3.

    Args:
        funnel: Rows from `funnel_rows`.
        earlier_funnel: The funnel of the build compared against, for its totals.
        earlier: Name of that build, suffixed to its token column.

    Returns:
        One row per domain, fewest tokens first, then the corpus total.
    """
    tokens: dict[str, int] = defaultdict(int)
    documents: dict[str, int] = defaultdict(int)
    sources: dict[str, int] = defaultdict(int)
    earlier_tokens: dict[str, int] = defaultdict(int)
    for row in funnel:
        if row["source"] == "TOTAL":
            continue
        tokens[row["domain"]] += row["tokens_estimated"]
        documents[row["domain"]] += row["final"]
        sources[row["domain"]] += 1
    for row in earlier_funnel:
        if row["source"] != "TOTAL":
            earlier_tokens[row["domain"]] += TOKENS_PER_WORD * int(row["final_words"])

    total = sum(tokens.values())
    rows = [
        {
            "domain": domain,
            "sources": sources[domain],
            "documents": documents[domain],
            "tokens_estimated": tokens[domain],
            f"tokens_estimated_{earlier}": earlier_tokens.get(domain, ""),
            "token_share": round(tokens[domain] / total, 4),
            "kpi_threshold": KPI4_TOKENS,
            "clears_kpi": tokens[domain] > KPI4_TOKENS,
        }
        for domain in sorted(tokens, key=tokens.get)
    ]
    rows.append(
        {
            "domain": "TOTAL",
            "sources": sum(sources.values()),
            "documents": sum(documents.values()),
            "tokens_estimated": total,
            f"tokens_estimated_{earlier}": sum(earlier_tokens.values()),
            "token_share": 1.0,
            "kpi_threshold": KPI3_TOKENS,
            "clears_kpi": total > KPI3_TOKENS,
        }
    )
    return rows


def corpus_dataset_rows(funnel: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Describe every source of the baseline corpus, for the record's Datasets section.

    Args:
        funnel: Rows from `funnel_rows`.

    Returns:
        One row per source with its domain, kind, access and sizes before and
        after curation.
    """
    return [
        {
            "source": row["source"],
            "domain": row["domain"],
            "kind": "raw web crawl" if row["domain"] == "web" else "curated",
            "access": row["access"],
            "converted": row["convert"],
            "finished": row["final"],
            "finished_words": row["final_words"],
        }
        for row in sorted(funnel, key=lambda row: row["source"])
        if row["source"] != "TOTAL"
    ]


def read_routes(config: Path) -> dict[str, str]:
    """Read the route each source takes in a candidate build's config.

    Args:
        config: A curation config whose `overrides:` block names a `profile`
            per source.

    Returns:
        The route name per source; a source without one is absent.
    """
    overrides = (yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("overrides") or {}
    return {source: entry["profile"] for source, entry in overrides.items() if (entry or {}).get("profile")}


def route_comparison_rows(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], routes: dict[str, str]
) -> list[dict[str, Any]]:
    """Set each source's retention in a candidate build beside the baseline's.

    Args:
        baseline: Rows from `funnel_rows` over the baseline corpus.
        candidate: Rows from `funnel_rows` over the candidate build.
        routes: The route per source, from `read_routes`.

    Returns:
        One row per source, the largest change in retention first, then the
        corpus total.

    Raises:
        ValueError: If the two builds hold different sources, or a source
            converted to a different number of documents in each.
    """
    before = {row["source"]: row for row in baseline}
    after = {row["source"]: row for row in candidate}
    if set(before) != set(after):
        raise ValueError(f"the builds hold different sources: {sorted(set(before) ^ set(after))}")
    unequal = sorted(source for source in after if after[source]["convert"] != before[source]["convert"])
    if unequal:
        raise ValueError(f"the builds converted different documents for {unequal}")
    rows = [
        {
            "source": source,
            "domain": row["domain"],
            "route": routes.get(source, ""),
            "retained_baseline": before[source]["retained"],
            "retained_candidate": row["retained"],
            "change": round((row["final"] - before[source]["final"]) / row["convert"], 4),
            "words_baseline": before[source]["final_words"],
            "words_candidate": row["final_words"],
        }
        for source, row in after.items()
    ]
    rows.sort(key=lambda row: (row["source"] == "TOTAL", -abs(row["change"])))
    return rows


def loss_change_rows(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], routes: dict[str, str]
) -> list[dict[str, Any]]:
    """Report how much more or less of each source every stage drops in a candidate build.

    Shares are over the source's converted documents, which both builds share
    (`route_comparison_rows` checks it), so a negative value is text the stage
    no longer drops, and a source's changes sum to minus its change in retention.

    Args:
        baseline: Rows from `funnel_rows` over the baseline corpus.
        candidate: Rows from `funnel_rows` over the candidate build.
        routes: The route per source, from `read_routes`.

    Returns:
        One row per source, in the candidate's funnel order, with the change
        per drop stage.
    """
    before = {row["source"]: loss_shares(row) for row in baseline if row["source"] != "TOTAL"}
    rows: list[dict[str, Any]] = []
    for row in candidate:
        if row["source"] == "TOTAL":
            continue
        after = loss_shares(row)
        changes = {stage: round(after[stage] - before[row["source"]][stage], 4) for stage in DROP_STAGES}
        rows.append({"source": row["source"], "route": routes.get(row["source"], ""), **changes})
    return rows


def check_lock(pretrain_dir: Path, config: Path) -> None:
    """Check that a build on disk is the one its config's lock file records, at the config's settings.

    A candidate config writes to one fixed folder, so a later build overwrites
    it; tables named after the config must come from the build it locked. The
    config may also have changed since that build, while the audit re-score
    applies the config's settings as they stand.

    Args:
        pretrain_dir: The build's `output_dir`.
        config: The config that made it; its lock file sits beside it.

    Raises:
        ValueError: If a unit on disk differs from its lock entry, is missing,
            or was built at settings other than the config's.
    """
    # load the lock and the config's expected hashes
    lock = yaml.safe_load(lock_path_for(config).read_text(encoding="utf-8"))
    curate = load_curate_config(config)
    folders = {folder[3:]: folder for folder in (*SCOPED_STAGES, COUNTED_STAGE, *CORPUS_STAGES)}

    # compare every unit on disk with its lock entry
    mismatched: list[str] = []
    for stage, folder in folders.items():
        entries = lock[stage] if stage in (name[3:] for name in SCOPED_STAGES) else {"": lock[stage]}
        for source, entry in entries.items():
            sentinel_path = pretrain_dir / folder / source / ".complete"
            sentinel = json.loads(sentinel_path.read_text(encoding="utf-8")) if sentinel_path.is_file() else {}
            differs = any(sentinel.get(key) != entry[key] for key in ("document_digest", "records_in", "records_out"))
            if differs or entry["config_hash"] != curate.expected_hash(stage, source or None):
                mismatched.append(f"{stage}/{source}" if source else stage)
    if mismatched:
        raise ValueError(f"{pretrain_dir} is not the build {lock_path_for(config).name} records: {mismatched}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file written by the sampler or the judge.

    Args:
        path: File to read.

    Returns:
        One dict per non-empty line, in file order.
    """
    # split on \n, not splitlines(): U+2028 in text would tear a JSON row
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def judge_input_rows(sample: list[dict[str, Any]], calibration: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spread the calibration documents evenly through a draw for one judge run.

    The judge reads documents in groups in file order, so spreading them puts
    each calibration document among fresh ones, judged in the same context as
    the documents the findings rest on. Ids stay as they are, so nothing marks
    a calibration document to the judge; one the draw already holds with the
    same text is judged once, there.

    Args:
        sample: The draw's documents, in file order.
        calibration: The hand-labelled documents, as the earlier audit's sample holds them.

    Returns:
        The fresh documents in their order, with the calibration documents the
        draw lacks placed at an even interval.

    Raises:
        ValueError: If the draw holds a calibration document's id with other text.
    """
    # refuse calibration ids that clash with the draw
    texts = {document["id"]: document["text"] for document in sample}
    clashing = [doc["id"] for doc in calibration if doc["id"] in texts and texts[doc["id"]] != doc["text"]]
    if clashing:
        raise ValueError(f"calibration ids {clashing} are in the draw with other text")

    # place the missing calibration documents at an even interval
    marked = [document for document in calibration if document["id"] not in texts]
    step = max(1, len(sample) // (len(marked) + 1))
    rows: list[dict[str, Any]] = []
    placed = 0
    for index, document in enumerate(sample, start=1):
        rows.append(document)
        if index % step == 0 and placed < len(marked):
            rows.append(marked[placed])
            placed += 1
    # a draw too short for every calibration document gets the rest at its end
    rows.extend(marked[placed:])
    return rows


def write_judge_input(sample_path: Path, destination: Path) -> None:
    """Write a draw with the calibration documents spread through it, for one judge run.

    Args:
        sample_path: The draw, as the sampler wrote it.
        destination: The judge input file to write.

    Raises:
        KeyError: If a calibration label's document is missing from the earlier audit's sample.
    """
    # read the audit sample and the calibration labels
    audit_path = AUDIT_DATA / "interim" / "sample.jsonl"
    audit_sample = {document["id"]: document for document in read_jsonl(audit_path)}
    labels = read_jsonl(CALIBRATION_LABELS)
    missing = [label["id"] for label in labels if label["id"] not in audit_sample]
    if missing:
        raise KeyError(f"calibration ids {missing} are not in {audit_path}")

    # spread the calibration documents through the draw
    calibration = [audit_sample[label["id"]] for label in labels]
    sample = read_jsonl(sample_path)
    rows = judge_input_rows(sample, calibration)

    # write the judge input
    with destination.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"wrote {len(rows)} documents ({len(rows) - len(sample)} calibration added) to {destination}")


def is_bad_text(verdict: dict[str, Any]) -> bool:
    """Decide whether a judged document is bad text at the lenient bar.

    Args:
        verdict: One judge verdict, carrying `coherence`, `text_type` and
            `adult_or_spam`.

    Returns:
        True for coherence 2 or lower, garbage, boilerplate, or adult or spam.
    """
    return verdict["coherence"] <= 2 or verdict["text_type"] in BAD_TEXT_TYPES or bool(verdict["adult_or_spam"])


def judged_drops(
    sample: Iterable[dict[str, Any]], verdicts: dict[str, dict[str, Any]], sources: set[str]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Collect the verdicts on documents each content filter dropped, per source.

    Args:
        sample: Sample rows, each carrying `id`, `dataset` and its `cells`
            (`stage`, `decision`).
        verdicts: Judge verdicts by document id.
        sources: The selected sources; a sampled source outside them is skipped.

    Returns:
        Verdicts keyed by stage and source.
    """
    drops: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in sample:
        verdict = verdicts.get(row["id"])
        if verdict is None or row["dataset"] not in sources:
            continue
        for cell in row["cells"]:
            if cell["decision"] == "dropped" and cell["stage"] in TARGETS:
                drops[(cell["stage"], row["dataset"])].append(verdict)
    return drops


def call_rate(share: float) -> str:
    """Call a rate against the record's bars (D2).

    Args:
        share: The rate.

    Returns:
        `holds` at or above the confirm bar, `fails` below the refute bar,
        `open` between them.
    """
    if share >= CONFIRM_RATE:
        return "holds"
    return "fails" if share < REFUTE_RATE else "open"


def rate_columns(
    name: str, verdicts: list[dict[str, Any]], test: Callable[[dict[str, Any]], bool] | None, call: bool
) -> dict[str, Any]:
    """Score a group of verdicts on one test, with its Wilson interval.

    Args:
        name: Prefix of the column names, such as `target`.
        verdicts: The judged documents in the group.
        test: Whether one verdict counts as a hit; None leaves the columns empty.
        call: Whether to call the rate against the record's bars (D2).

    Returns:
        `<name>_hits`, `_precision`, `_low`, `_high` and `_call`, all empty
        when there is no test or no verdict.
    """
    if test is None or not verdicts:
        return {f"{name}_{key}": "" for key in ("hits", "precision", "low", "high", "call")}
    hits = sum(1 for verdict in verdicts if test(verdict))
    low, high = wilson(hits, len(verdicts))
    return {
        f"{name}_hits": hits,
        f"{name}_precision": round(hits / len(verdicts), 4),
        f"{name}_low": round(low, 4),
        f"{name}_high": round(high, 4),
        f"{name}_call": call_rate(hits / len(verdicts)) if call else "",
    }


def precision_rows(drops: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Score each content filter's drops on its target and on bad text.

    Args:
        drops: Verdicts keyed by stage and source, from `judged_drops`.

    Returns:
        Per filter, a pooled row then one row per source, in pipeline order.
        A source with fewer than `MIN_SOURCE_DROPS` judged drops is listed
        with `read` false and no call; the language filter has no bad-text
        columns.
    """
    rows: list[dict[str, Any]] = []
    for stage, is_target in TARGETS.items():
        per_source = sorted((source, verdicts) for (stg, source), verdicts in drops.items() if stg == stage)
        pooled = [verdict for _, verdicts in per_source for verdict in verdicts]
        for source, verdicts in [("pooled", pooled), *per_source]:
            read = source == "pooled" or len(verdicts) >= MIN_SOURCE_DROPS
            bad_test = is_bad_text if stage in BAD_TEXT_STAGES else None
            rows.append(
                {
                    "stage": stage,
                    "source": source,
                    "drops_judged": len(verdicts),
                    "read": read,
                    **rate_columns("target", verdicts, is_target, read),
                    **rate_columns("bad_text", verdicts, bad_test, read),
                }
            )
    return rows


def agreement_rows(labels: list[dict[str, Any]], verdicts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Measure how far the judge agrees with the person on each test a finding reads.

    Args:
        labels: The person's calibration labels, on the rubric's fields.
        verdicts: The judge run's verdicts by document id, holding every labelled document.

    Returns:
        One row per test: bad text at the lenient bar, which alone carries the
        gate (D3), then each filter's target (D1), with Cohen's kappa, raw
        agreement and how often each side says yes.

    Raises:
        KeyError: If a labelled document has no verdict in the run.
    """
    missing = [label["id"] for label in labels if label["id"] not in verdicts]
    if missing:
        raise KeyError(f"calibration ids {missing} have no verdict in the judge run")

    # score the judge against the person on each test
    pairs = [(label, verdicts[label["id"]]) for label in labels]
    rows: list[dict[str, Any]] = []
    for test_name, test in [("bad text", is_bad_text), *TARGETS.items()]:
        calls = [(test(label), test(verdict)) for label, verdict in pairs]
        kappa, raw = cohen_kappa(calls)
        rows.append(
            {
                "test": test_name,
                "documents": len(calls),
                "person_yes": sum(person for person, _ in calls),
                "judge_yes": sum(judge for _, judge in calls),
                "kappa": round(kappa, 3),
                "raw_agreement": round(raw, 3),
                "passes_gate": kappa >= GATE_KAPPA if test_name == "bad text" else "",
            }
        )
    return rows


def clause_rows(precision: list[dict[str, Any]], gate_passed: bool) -> list[dict[str, Any]]:
    """Call each hypothesis clause from the rates it reads (Predictions, D2).

    Args:
        precision: Rows from `precision_rows`.
        gate_passed: Whether the judge run passed the agreement gate (D3),
            carried on every row so no call is read without it.

    Returns:
        One row per clause, H1 to H5, with how many of its rates were read and
        how each was called, its lowest rate, and the clause's call: confirmed
        when every rate holds, refuted when any fails, inconclusive otherwise.
    """
    # a filter with no judged drops has a pooled row but no rate to read
    read = [row for row in precision if row["read"] and row["drops_judged"]]

    # collect the rates each clause reads
    rates_by_clause = {
        clause: [(row, "target") for row in read if row["stage"] == stage] for clause, stage in TARGET_CLAUSES.items()
    }
    rates_by_clause["H5"] = [(row, "bad_text") for row in read if row["stage"] in BAD_TEXT_STAGES]

    # call each clause
    rows: list[dict[str, Any]] = []
    for clause, scored in rates_by_clause.items():
        calls = [row[f"{column}_call"] for row, column in scored]
        if calls and all(call == "holds" for call in calls):
            verdict = "confirmed"
        else:
            verdict = "refuted" if "fails" in calls else "inconclusive"
        lowest_rate, lowest_at = "", ""
        if scored:
            lowest, column = min(scored, key=lambda pair: pair[0][f"{pair[1]}_precision"])
            lowest_rate, lowest_at = lowest[f"{column}_precision"], f"{lowest['stage']} / {lowest['source']}"
        rows.append(
            {
                "clause": clause,
                "rates_read": len(calls),
                "holds": calls.count("holds"),
                "open": calls.count("open"),
                "fails": calls.count("fails"),
                "lowest_rate": lowest_rate,
                "lowest_at": lowest_at,
                "call": verdict,
                "gate_passed": gate_passed,
            }
        )
    return rows


def _trade_off_row(
    stage: str, source: str, dropped: int, judged: int, bad_share: float, call: bool, gate_passed: bool
) -> dict[str, Any]:
    """Turn one filter's drops on one group into bad text removed and good text lost.

    Args:
        stage: The filter.
        source: The source, or `pooled`.
        dropped: Documents the filter drops in the build.
        judged: How many of its drops the judge read.
        bad_share: The share of the drops estimated to be bad.
        call: Whether to call the group at the 1:1 rate (D12).
        gate_passed: Whether the judge run passed the agreement gate (D3).

    Returns:
        One row of `trade_off_rows`.
    """
    bad_removed = round(dropped * bad_share)
    return {
        "stage": stage,
        "source": source,
        "dropped": dropped,
        "drops_judged": judged,
        "bad_share": round(bad_share, 4),
        "bad_removed": bad_removed,
        "good_lost": dropped - bad_removed,
        "call": ("keep" if bad_share >= KEEP_BAD_SHARE else "switch off") if call else "",
        "gate_passed": gate_passed,
    }


def trade_off_rows(
    funnel: list[dict[str, Any]], drops: dict[tuple[str, str], list[dict[str, Any]]], gate_passed: bool
) -> list[dict[str, Any]]:
    """Estimate, per filter and source, how much bad text a filter removes and how much good text it loses.

    Args:
        funnel: Rows from `funnel_rows` for the build the drops were sampled from.
        drops: Verdicts keyed by stage and source, from `judged_drops`, every
            source among the funnel's.
        gate_passed: Whether the judge run passed the agreement gate (D3),
            carried on every row so no call is read without it.

    Returns:
        Per filter, in pipeline order, a pooled row then one row per source
        with judged drops, most good text lost first. A drop counts as bad by
        the filter's bad-text test, and for the language filter by its target,
        not Slovene (D1). The pooled row sums the sources with judged drops,
        each weighing by what it drops, and carries no call. A source with at
        least `MIN_SOURCE_DROPS` judged drops is called `keep` or `switch off`
        at the 1:1 rate (D12).

    Raises:
        KeyError: If a source with judged drops is missing from the funnel.
    """
    # estimate bad and good text per filter
    stage_columns = [stage[3:] for stage in SCOPED_STAGES]
    counts = {row["source"]: row for row in funnel if row["source"] != "TOTAL"}
    rows: list[dict[str, Any]] = []
    for previous, stage in zip(stage_columns, stage_columns[1:]):
        is_bad = is_bad_text if stage in BAD_TEXT_STAGES else TARGETS[stage]
        per_source = []
        for (filter_stage, source), verdicts in drops.items():
            if filter_stage != stage:
                continue
            dropped = counts[source][previous] - counts[source][stage]
            share = sum(is_bad(verdict) for verdict in verdicts) / len(verdicts)
            judged = len(verdicts)
            per_source.append((source, dropped, judged, share))
        total_dropped = sum(dropped for _, dropped, _, _ in per_source)
        if total_dropped:
            pooled_share = sum(dropped * share for _, dropped, _, share in per_source) / total_dropped
            total_judged = sum(judged for _, _, judged, _ in per_source)
            rows.append(_trade_off_row(stage, "pooled", total_dropped, total_judged, pooled_share, False, gate_passed))
        source_rows = [
            _trade_off_row(stage, source, dropped, judged, share, judged >= MIN_SOURCE_DROPS, gate_passed)
            for source, dropped, judged, share in per_source
        ]
        rows.extend(sorted(source_rows, key=lambda row: -row["good_lost"]))
    return rows


def filter_drops(
    sample: Iterable[dict[str, Any]], verdicts: dict[str, dict[str, Any]], sources: set[str], stage: str
) -> dict[str, dict[str, str]]:
    """Pick the judged documents one filter dropped in a sample.

    Args:
        sample: Sample rows, each carrying `id`, `dataset`, `text` and its `cells`.
        verdicts: Judge verdicts by document id.
        sources: The selected sources; a sampled source outside them is skipped.
        stage: The filter, such as `quality`.

    Returns:
        Per source, the text the judge read (the document's opening) by document id.
    """
    picked: dict[str, dict[str, str]] = defaultdict(dict)
    for row in sample:
        if row["id"] not in verdicts or row["dataset"] not in sources:
            continue
        if any(cell["stage"] == stage and cell["decision"] == "dropped" for cell in row["cells"]):
            picked[row["dataset"]][row["id"]] = row["text"]
    return dict(picked)


def _documents_in_shard(task: tuple[Path, dict[str, str]]) -> list[tuple[str, str | None]]:
    """Read the wanted documents out of one shard.

    Args:
        task: The shard, and the opening the judge read per wanted id.

    Returns:
        Per wanted document the shard holds, repeats included, its id and its
        full text, or None for the text when it does not start with the opening.
    """
    path, openings = task
    found: list[tuple[str, str | None]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            # a quote inside text is escaped, so the first match is the id key
            match = ID_PATTERN.search(line)
            if match is None or json.loads(f'"{match.group(1)}"') not in openings:
                continue
            document = json.loads(line)
            opening = openings.get(document["id"])
            if opening is not None:
                found.append((document["id"], document["text"] if document["text"].startswith(opening) else None))
    return found


def fetch_full_texts(
    stage_dir: Path, openings: dict[str, dict[str, str]], cache: Path, workers: int
) -> tuple[dict[str, str], set[str]]:
    """Fetch the full text of documents the judge read only the opening of.

    The sampler cut long documents short, and a filter has to see the whole
    text, so each one is read again from a stage folder. A document missing
    there was dropped before that stage. The result is cached and reused
    while every source's sentinel and the wanted openings are unchanged.

    Args:
        stage_dir: The stage folder to read, one subfolder per source.
        openings: Per source, the text the judge read by document id.
        cache: JSON file holding the result and the inputs it was read from.
        workers: Shards read at once.

    Returns:
        Full text by document id, for the documents the folder holds with the
        text the judge read; and the ids the folder holds only with other text.
    """
    # key the cache on the openings and the stage's sentinels
    key = {
        "format": FETCH_FORMAT,
        "openings": hashlib.sha256(json.dumps(openings, sort_keys=True).encode("utf-8")).hexdigest(),
        "digests": {
            source: json.loads((stage_dir / source / ".complete").read_text(encoding="utf-8"))["document_digest"]
            for source in sorted(openings)
        },
    }

    # reuse the cache while its key is unchanged
    if cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached["key"] == key:
            return cached["texts"], set(cached["changed"])

    # read the wanted documents from every shard
    tasks = [
        (shard, openings[source])
        for source in sorted(openings)
        for shard in sorted((stage_dir / source).glob("*.jsonl.gz"))
    ]
    texts: dict[str, str] = {}
    seen: set[str] = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for found in tqdm(pool.map(_documents_in_shard, tasks), total=len(tasks), desc=f"reading {stage_dir.name}"):
            for doc_id, text in found:
                seen.add(doc_id)
                # one id can carry several texts (issue #6); keep the one the judge read
                if text is not None:
                    texts.setdefault(doc_id, text)

    # write the cache
    changed = seen - set(texts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".partial")
    partial.write_text(
        json.dumps({"key": key, "texts": texts, "changed": sorted(changed)}, ensure_ascii=False), encoding="utf-8"
    )
    partial.replace(cache)
    return texts, changed


def candidate_filters(
    config: Path, sources: Iterable[str], stage: str, settings: dict[str, Any] | None = None
) -> dict[str, StageFilter | None]:
    """Build the quality or repetition filter each source meets in a candidate build.

    Args:
        config: The candidate build's curation config.
        sources: The sources to build a filter for.
        stage: `quality` or `repetition`.
        settings: Knobs merged over every source's own, as a setting change
            tried on top of the build; None builds the filters as built.

    Returns:
        Per source, its filter with its route's and its own settings; None
        where the route switches the filter off.
    """
    # load the config's profiles and stop words
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    overrides = resolve_profiles(cfg.get("profiles"), cfg.get("overrides"))
    stopwords, _ = load_stopwords(cfg["stopwords"])

    # build each source's filter
    filters: dict[str, StageFilter | None] = {}
    for source in sources:
        knobs = {**effective_stage_config(cfg, overrides, source, stage), **(settings or {})}
        if knobs.get("enabled") is False:
            filters[source] = None
            continue
        # use the stages' own builders so defaults and casts match the build
        if stage == "repetition":
            filters[source] = GopherRepetitionFilter(
                **asdict(_build_repetition_config(knobs)), language=Languages.slovenian
            )
        else:
            filters[source] = LetterShareGopherQualityFilter(
                language=Languages.slovenian, stop_words=sorted(stopwords), **asdict(_build_quality_config(knobs))
            )
    return filters


def refilter_rows(
    openings: dict[str, dict[str, str]],
    texts: dict[str, str],
    changed: set[str],
    verdicts: dict[str, dict[str, Any]],
    filters: dict[str, LetterShareGopherQualityFilter | None],
    routes: dict[str, str],
) -> list[dict[str, Any]]:
    """Re-apply a candidate's quality filter to the documents it dropped in the earlier audit.

    A document the candidate filter keeps is rescued; the rest are its drops,
    scored on the quality target and on bad text as `precision_rows` scores
    the audit's own drops.

    Args:
        openings: Per source, the audit's judged quality drops, from `filter_drops`.
        texts: Their full text, from `fetch_full_texts`.
        changed: The ids the candidate holds only with text other than the
            judged one; they are counted and left out, since the verdict was
            on other text. Any other id missing from `texts` is absent: an
            earlier filter drops it, or the source's ids changed since the audit.
        verdicts: Judge verdicts by document id.
        filters: The candidate's quality filter per source, from `candidate_filters`.
        routes: The route per source, from `read_routes`.

    Returns:
        A row pooled over every source, one per route, then one per source,
        each with the rescued documents' bad-text share and the remaining
        drops' rates. A group with fewer than `MIN_SOURCE_DROPS` remaining
        drops gets no call.
    """
    # re-apply the filter to every judged drop
    rescued: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dropped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source, ids in sorted(openings.items()):
        quality_filter = filters[source]
        for doc_id in sorted(ids):
            if doc_id not in texts:
                continue
            kept = quality_filter is None or quality_filter.filter(Document(text=texts[doc_id], id=doc_id)) is True
            (rescued if kept else dropped)[source].append(verdicts[doc_id])

    def group(route: str, source: str, members: list[str]) -> dict[str, Any]:
        """Score one group of sources pooled together."""
        saved = [verdict for member in members for verdict in rescued[member]]
        still_dropped = [verdict for member in members for verdict in dropped[member]]
        read = len(still_dropped) >= MIN_SOURCE_DROPS
        return {
            "route": route,
            "source": source,
            "drops_judged": sum(len(openings[member]) for member in members),
            "text_changed": sum(1 for member in members for doc_id in openings[member] if doc_id in changed),
            "absent": sum(
                1 for member in members for doc_id in openings[member] if doc_id not in texts and doc_id not in changed
            ),
            "reach_quality": len(saved) + len(still_dropped),
            "rescued": len(saved),
            **rate_columns("rescued_bad_text", saved, is_bad_text, call=False),
            "still_dropped": len(still_dropped),
            **rate_columns("target", still_dropped, TARGETS["quality"], read),
            **rate_columns("bad_text", still_dropped, is_bad_text, read),
        }

    # score the groups: all sources, each route, each source
    by_route: dict[str, list[str]] = defaultdict(list)
    for source in sorted(openings):
        by_route[routes.get(source, "")].append(source)
    rows = [group("all", "pooled", sorted(openings))]
    rows += [group(route, "pooled", members) for route, members in sorted(by_route.items())]
    rows += [group(route, source, [source]) for route, members in sorted(by_route.items()) for source in members]
    return rows


def _switch_off(stage_filter: StageFilter, reason: str) -> tuple[str, StageFilter]:
    """Name the setting behind a drop reason and switch it off on a copy of the filter.

    Args:
        stage_filter: A quality or repetition filter.
        reason: The drop reason the filter returned.

    Returns:
        The setting's name and the copy without it. Each n-gram family of the
        repetition filter, `top_n_grams` or `dup_n_grams`, is one setting, so
        all its sizes are switched off together.
    """
    switched = copy.copy(stage_filter)
    if not isinstance(stage_filter, GopherRepetitionFilter):
        setting = REASON_SETTINGS[reason]
        setattr(switched, setting, 0)
    elif reason.startswith("top_"):
        setting = "top_n_grams"
        switched.top_n_grams = ()
    elif reason.startswith("duplicated_"):
        setting = "dup_n_grams"
        switched.dup_n_grams = ()
    else:
        # the line and paragraph reasons are named after their own settings
        setting = reason
        setattr(switched, setting, None)
    return setting, switched


def failing_rules(stage_filter: StageFilter, doc: Document) -> list[str]:
    """List every rule of a quality or repetition filter a document fails, in the filter's order.

    The filter stops at the first rule a document fails, so each failing rule
    is switched off in turn and the filter run again.

    Args:
        stage_filter: The filter; its rules are switched off on copies.
        doc: The document.

    Returns:
        The failed rules, first failure first, named as `_switch_off` names
        them; empty for a kept document.
    """
    failed: list[str] = []
    result = stage_filter.filter(doc)
    while result is not True:
        rule, stage_filter = _switch_off(stage_filter, result[1])
        failed.append(rule)
        result = stage_filter.filter(doc)
    return failed


def drop_rule_rows(
    openings: dict[str, dict[str, str]],
    texts: dict[str, str],
    verdicts: dict[str, dict[str, Any]],
    filters: dict[str, LetterShareGopherQualityFilter | None],
    routes: dict[str, str],
) -> list[dict[str, Any]]:
    """Group the documents a candidate's quality filter still drops by the rules they fail.

    Args:
        openings: Per source, the audit's judged quality drops, from `filter_drops`.
        texts: Their full text, from `fetch_full_texts`; other ids are skipped.
        verdicts: Judge verdicts by document id.
        filters: The candidate's quality filter per source, from `candidate_filters`.
        routes: The route per source, from `read_routes`.

    Returns:
        One row per route, source and set of failed rules, with how many
        documents fail exactly that set and how many of them the judge found
        to be the quality target or bad text. A set of one rule counts the
        documents that loosening that rule alone would keep.
    """
    groups: dict[tuple[str, str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    for source, ids in sorted(openings.items()):
        if filters[source] is None:
            continue
        for doc_id in sorted(ids):
            if doc_id not in texts:
                continue
            failed = failing_rules(filters[source], Document(text=texts[doc_id], id=doc_id))
            if failed:
                groups[(routes.get(source, ""), source, tuple(failed))].append(verdicts[doc_id])
    return [
        {
            "route": route,
            "source": source,
            "first_rule": failed[0],
            "failed_rules": "+".join(failed),
            "still_dropped": len(group),
            "target_hits": sum(1 for verdict in group if TARGETS["quality"](verdict)),
            "bad_text_hits": sum(1 for verdict in group if is_bad_text(verdict)),
        }
        for (route, source, failed), group in sorted(groups.items())
    ]


def merge_drops(*picked: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """Merge several samples' judged drops of one filter, a later sample's opening winning.

    Args:
        *picked: Per sample, the openings by document id per source, from `filter_drops`.

    Returns:
        Per source, every sample's openings by document id.
    """
    merged: dict[str, dict[str, str]] = defaultdict(dict)
    for openings in picked:
        for source, source_openings in openings.items():
            merged[source].update(source_openings)
    return dict(merged)


def rule_trade_off_rows(
    stage: str,
    openings: dict[str, dict[str, str]],
    texts: dict[str, str],
    verdicts: dict[str, dict[str, Any]],
    fresh_ids: set[str],
    filters: dict[str, StageFilter | None],
    funnel: list[dict[str, Any]],
    gate_passed: bool,
) -> list[dict[str, Any]]:
    """Estimate, per source and set of failed rules, the bad text a filter removes and the good text it loses.

    Args:
        stage: `quality` or `repetition`.
        openings: Per source, the judged drops of this filter from both samples.
        texts: Their full text, from `fetch_full_texts`; other ids are skipped.
        verdicts: Judge verdicts by document id, from both samples.
        fresh_ids: The ids judged in the fresh draw.
        filters: The candidate's filter per source, from `candidate_filters`.
        funnel: Rows from `funnel_rows` for the candidate build.
        gate_passed: Whether the fresh judge run passed the agreement gate
            (D3), carried on every row.

    Returns:
        One row per source and set of failed rules, most good text lost first.
        A source's judged documents the candidate filter still drops stand for
        all the documents it drops there, each weighing the same, so a set's
        share of them scales to the build. Documents it keeps are left out.
    """
    stage_columns = [name[3:] for name in SCOPED_STAGES]
    previous = stage_columns[stage_columns.index(stage) - 1]
    counts = {row["source"]: row for row in funnel if row["source"] != "TOTAL"}
    rows: list[dict[str, Any]] = []
    for source, ids in sorted(openings.items()):
        if filters[source] is None:
            continue
        groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for doc_id in sorted(ids):
            if doc_id in texts:
                failed = failing_rules(filters[source], Document(text=texts[doc_id], id=doc_id))
                if failed:
                    groups[tuple(failed)].append(doc_id)
        judged = sum(len(members) for members in groups.values())
        dropped = counts[source][previous] - counts[source][stage]
        for failed, members in groups.items():
            bad = sum(is_bad_text(verdicts[doc_id]) for doc_id in members)
            estimated = round(dropped * len(members) / judged)
            bad_removed = round(dropped * bad / judged)
            rows.append(
                {
                    "stage": stage,
                    "source": source,
                    "failed_rules": "+".join(failed),
                    "judged": len(members),
                    "judged_fresh": sum(doc_id in fresh_ids for doc_id in members),
                    "bad_share": round(bad / len(members), 4),
                    "dropped": estimated,
                    "bad_removed": bad_removed,
                    "good_lost": estimated - bad_removed,
                    "gate_passed": gate_passed,
                }
            )
    return sorted(rows, key=lambda row: -row["good_lost"])


def read_setting_changes(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Read the setting changes tried on each route.

    Args:
        path: A YAML file with a `changes` map: route, then change name, then
            its `stage` and `settings`.

    Returns:
        Per route, each variant's settings per filter: every change by name,
        then, where the route has several, all of them merged under `ALL_CHANGES`.

    Raises:
        ValueError: If a change names a filter other than quality or
            repetition, or a setting that filter does not have.
    """
    knobs = {
        "quality": {field.name for field in fields(_build_quality_config({}))} | {"enabled"},
        "repetition": {field.name for field in fields(_build_repetition_config({}))} | {"enabled"},
    }
    changes = yaml.safe_load(path.read_text(encoding="utf-8"))["changes"]
    variants: dict[str, dict[str, dict[str, Any]]] = {}
    for route, route_changes in changes.items():
        variants[route] = {}
        merged: dict[str, dict[str, Any]] = defaultdict(dict)
        for name, change in route_changes.items():
            stage = change["stage"]
            if stage not in knobs:
                raise ValueError(f"setting change {name!r} on route {route!r} names stage {stage!r}")
            unknown = sorted(set(change["settings"]) - knobs[stage])
            if unknown:
                raise ValueError(f"setting change {name!r} on route {route!r} sets unknown {stage} knobs {unknown}")
            variants[route][name] = {stage: change["settings"]}
            merged[stage].update(change["settings"])
        if len(route_changes) > 1:
            variants[route][ALL_CHANGES] = dict(merged)
    return variants


def _rescued_by_variant(
    task: tuple[str, str, StageFilter, list[tuple[StageFilter | None, StageFilter | None]]],
) -> list[bool] | None:
    """Run one judged drop through the filters as built and under each variant.

    Args:
        task: The document's id and full text, the filter that drops it in
            the build, and per variant its filter at that stage and the
            filter after it (None for one switched off or for none).

    Returns:
        None when the built filter keeps the document; else per variant
        whether both its filters keep it.
    """
    doc_id, text, built, variants = task
    doc = Document(text=text, id=doc_id)
    if built.filter(doc) is True:
        return None
    return [all(stage_filter is None or stage_filter.filter(doc) is True for stage_filter in pair) for pair in variants]


def rescue_outcomes(
    config: Path,
    variants: dict[str, dict[str, dict[str, Any]]],
    routes: dict[str, str],
    openings: dict[str, dict[str, dict[str, str]]],
    texts: dict[str, dict[str, str]],
    workers: int,
) -> dict[tuple[str, str, str], dict[str, bool]]:
    """Find which judged drops each setting variant would keep.

    A quality drop a variant keeps must also pass that variant's repetition
    filter, the next one it meets; a repetition drop already passed quality.

    Args:
        config: The candidate build's curation config.
        variants: Per route, each variant's settings per filter, from `read_setting_changes`.
        routes: The route per source, from `read_routes`.
        openings: Per filter, then per source, the judged drops of both samples.
        texts: Per filter, their full text by id; other ids are skipped.
        workers: Documents filtered at once.

    Returns:
        Per filter, source and document id the build drops, whether each of
        its route's variants keeps it. Sources on a route without changes,
        and those whose filter the build switches off, are left out.
    """
    # pair every judged drop with the filters of each variant
    tasks: list[tuple[str, str, StageFilter, list[tuple[StageFilter | None, StageFilter | None]]]] = []
    keys: list[tuple[tuple[str, str, str], list[str]]] = []
    for stage, stage_openings in openings.items():
        for route, route_variants in variants.items():
            sources = sorted(source for source in stage_openings if routes.get(source) == route)
            built = candidate_filters(config, sources, stage)
            pairs = {source: [] for source in sources}
            for settings in route_variants.values():
                stage_filters = candidate_filters(config, sources, stage, settings.get(stage))
                after = candidate_filters(config, sources, "repetition", settings.get("repetition"))
                for source in sources:
                    pairs[source].append((stage_filters[source], after[source] if stage == "quality" else None))
            for source in sources:
                if built[source] is None:
                    continue
                for doc_id in sorted(stage_openings[source]):
                    if doc_id in texts[stage]:
                        tasks.append((doc_id, texts[stage][doc_id], built[source], pairs[source]))
                        keys.append(((stage, source, doc_id), list(route_variants)))

    # run the drops through the filters
    outcomes: dict[tuple[str, str, str], dict[str, bool]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(_rescued_by_variant, tasks)
        for (key, names), rescued in tqdm(zip(keys, results), total=len(tasks), desc="trying setting changes"):
            if rescued is not None:
                outcomes[key] = dict(zip(names, rescued))
    return outcomes


def _rescue_row(route: str, variant: str, source: str, parts: list[FilterRescue], gate_passed: bool) -> dict[str, Any]:
    """Scale one group's rescued judged drops to the documents a variant would keep.

    Args:
        route: The route.
        variant: The change, or `ALL_CHANGES`.
        source: The source, or `pooled`.
        parts: Per source and filter, what the variant keeps of its drops.
        gate_passed: Whether the fresh judge run passed the agreement gate (D3).

    Returns:
        One row of `setting_change_rows`; only a pooled row with at least
        `MIN_SOURCE_DROPS` rescued judged drops is called.
    """
    rescued = sum(round(part.dropped * part.kept / part.judged) for part in parts)
    bad = sum(round(part.dropped * part.bad / part.judged) for part in parts)
    kept_judged = sum(part.kept for part in parts)
    bad_share = bad / rescued if rescued else 0.0
    called = source == "pooled" and kept_judged >= MIN_SOURCE_DROPS
    return {
        "route": route,
        "change": variant,
        "source": source,
        "drops_judged": sum(part.judged for part in parts),
        "rescued_judged": kept_judged,
        "rescued_bad_share": round(bad_share, 4),
        "rescued": rescued,
        "bad_gained": bad,
        "good_gained": rescued - bad,
        "call": ("adopt" if bad_share < KEEP_BAD_SHARE else "reject") if called else "",
        "gate_passed": gate_passed,
    }


def setting_change_rows(
    outcomes: dict[tuple[str, str, str], dict[str, bool]],
    routes: dict[str, str],
    verdicts: dict[str, dict[str, Any]],
    funnel: list[dict[str, Any]],
    gate_passed: bool,
) -> list[dict[str, Any]]:
    """Estimate, per route and setting change, the good and bad text it would keep.

    Args:
        outcomes: From `rescue_outcomes`.
        routes: The route per source, from `read_routes`.
        verdicts: Judge verdicts by document id, from both samples.
        funnel: Rows from `funnel_rows` for the candidate build.
        gate_passed: Whether the fresh judge run passed the agreement gate
            (D3), carried on every row.

    Returns:
        Per route and variant, a pooled row then one row per source, most
        good text gained first. A source's judged drops at a filter stand for
        everything that filter drops there, as in `rule_trade_off_rows`, so
        the share a variant keeps scales to the build. The pooled row sums
        its sources and is called `adopt` when less than half of what it
        keeps is bad (D12, D16).
    """
    # group the judged drops by filter and source
    stage_columns = [name[3:] for name in SCOPED_STAGES]
    counts = {row["source"]: row for row in funnel if row["source"] != "TOTAL"}
    judged: dict[tuple[str, str], list[str]] = defaultdict(list)
    for stage, source, doc_id in outcomes:
        judged[(stage, source)].append(doc_id)

    # count what each variant keeps
    parts: dict[tuple[str, str], dict[str, list[FilterRescue]]] = defaultdict(lambda: defaultdict(list))
    for (stage, source), ids in sorted(judged.items()):
        previous = stage_columns[stage_columns.index(stage) - 1]
        dropped = counts[source][previous] - counts[source][stage]
        for variant in outcomes[(stage, source, ids[0])]:
            kept = [doc_id for doc_id in ids if outcomes[(stage, source, doc_id)][variant]]
            bad = sum(is_bad_text(verdicts[doc_id]) for doc_id in kept)
            parts[(routes[source], variant)][source].append(FilterRescue(dropped, len(ids), len(kept), bad))

    # build the pooled and per-source rows
    rows: list[dict[str, Any]] = []
    for (route, variant), by_source in parts.items():
        pooled = [part for source_parts in by_source.values() for part in source_parts]
        rows.append(_rescue_row(route, variant, "pooled", pooled, gate_passed))
        source_rows = [_rescue_row(route, variant, source, by_source[source], gate_passed) for source in by_source]
        rows.extend(sorted(source_rows, key=lambda row: -row["good_gained"]))
    return rows


class Gain(NamedTuple):
    """Documents a looser build gains on one group, the bad text among them, and that estimate's variance."""

    gained: float
    bad: float
    variance: float


def _gain_row(
    route: str, source: str, gain: Gain, predicted: dict[str, Any] | None, gate_passed: bool
) -> dict[str, Any]:
    """Turn one group's measured gain into a row beside what step 10 predicted.

    Args:
        route: The route.
        source: The source, or `pooled`.
        gain: The group's measured gain.
        predicted: The group's row from `setting_change_rows`, or None.
        gate_passed: Whether the judge run on the looser build's draw passed the agreement gate (D3).

    Returns:
        One row of `gain_rows`.
    """
    margin = INTERVAL_Z * math.sqrt(gain.variance)
    return {
        "route": route,
        "source": source,
        "gained": round(gain.gained),
        "bad_gained": round(gain.bad),
        "bad_gained_low": round(gain.bad - margin),
        "bad_gained_high": round(gain.bad + margin),
        "good_gained": round(gain.gained - gain.bad),
        "predicted_good_gained": predicted["good_gained"] if predicted else "",
        "predicted_bad_gained": predicted["bad_gained"] if predicted else "",
        "gate_passed": gate_passed,
    }


def _route_variant(route: str, route_variants: dict[str, dict[str, Any]]) -> str:
    """Name the variant that applies every setting change of a route.

    Args:
        route: The route.
        route_variants: Its variants, from `read_setting_changes`.

    Returns:
        `ALL_CHANGES` where the route has several changes, else its one change.

    Raises:
        ValueError: If the route has several changes but no variant applying them all.
    """
    if ALL_CHANGES in route_variants:
        return ALL_CHANGES
    if len(route_variants) != 1:
        raise ValueError(f"route {route!r} has changes {sorted(route_variants)} but no {ALL_CHANGES!r} variant")
    return next(iter(route_variants))


def _filter_gain(
    stage: str,
    source: str,
    counts: tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]],
    drops: tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[tuple[str, str], list[dict[str, Any]]]],
) -> Gain:
    """Measure what one filter drops on one source in the frozen build less what it drops in the looser one.

    Args:
        stage: The filter.
        source: The source.
        counts: Funnel rows by source, frozen build first.
        drops: Judged drops by stage and source, frozen build first.

    Returns:
        The difference, which may be negative where the looser build feeds
        the filter more documents.

    Raises:
        ValueError: If a build's filter drops documents of the source none of
            whose drops was judged.
    """
    gain = Gain(0.0, 0.0, 0.0)
    for sign, build, build_drops in zip((1, -1), counts, drops):
        dropped = build[source][FILTER_INPUTS[stage][3:]] - build[source][stage]
        if not dropped:
            continue
        verdicts = build_drops.get((stage, source))
        if not verdicts:
            raise ValueError(f"{stage} drops {dropped} documents of {source} but none of them was judged")
        hits = sum(is_bad_text(verdict) for verdict in verdicts)
        adjusted = (hits + INTERVAL_Z**2 / 2) / (len(verdicts) + INTERVAL_Z**2)
        gain = Gain(
            gain.gained + sign * dropped,
            gain.bad + sign * dropped * hits / len(verdicts),
            gain.variance + dropped**2 * adjusted * (1 - adjusted) / len(verdicts),
        )
    return gain


def gain_rows(
    frozen: list[dict[str, Any]],
    loosened: list[dict[str, Any]],
    frozen_drops: dict[tuple[str, str], list[dict[str, Any]]],
    loosened_drops: dict[tuple[str, str], list[dict[str, Any]]],
    routes: dict[str, str],
    variants: dict[str, dict[str, dict[str, Any]]],
    predicted: list[dict[str, Any]],
    gate_passed: bool,
) -> list[dict[str, Any]]:
    """Measure the good and bad text a looser build keeps that the frozen build dropped.

    Both builds feed the same documents into the quality filter, so what the
    looser build gains before dedup is what the frozen build's quality and
    repetition filters drop together minus what the looser ones drop
    together, and the bad text gained is the same difference of bad
    documents dropped: each filter's drops times the bad share of its judged
    drops. A filter a route leaves unchanged drops the same documents in
    both builds, so it adds nothing and is not estimated.

    Args:
        frozen: Rows from `funnel_rows` for the frozen build.
        loosened: Rows from `funnel_rows` for the looser build.
        frozen_drops: Verdicts on the frozen build's drops by stage and source, from `judged_drops`.
        loosened_drops: The same for the looser build's drops.
        routes: The route per source, from `read_routes`.
        variants: Per route, each variant's settings per filter, from
            `read_setting_changes`; the variant with every change of a route
            names the filters it changes and stands for the looser build.
        predicted: Rows from `setting_change_rows` for those variants.
        gate_passed: Whether the judge run on the looser build's draw passed the agreement gate (D3).

    Returns:
        Per route, a pooled row then one row per source, most good text gained
        first. Bad text gained carries a 95% normal-approximation interval:
        each judged share adds its binomial variance, at the Agresti-Coull
        adjusted share so a share of 0 or 1 still counts, scaled by its drops
        squared. Neither the estimate nor its interval is cut, so a source's
        may fall below zero by chance.

    Raises:
        ValueError: If a source enters the quality filter with a different
            count in each build, or a filter its route leaves unchanged drops
            a different count in each build.
    """
    # pick each route's variant and its predicted row
    counts = (
        {row["source"]: row for row in frozen if row["source"] != "TOTAL"},
        {row["source"]: row for row in loosened if row["source"] != "TOTAL"},
    )
    chosen = {route: _route_variant(route, route_variants) for route, route_variants in variants.items()}
    predicted_by = {(row["route"], row["source"]): row for row in predicted if row["change"] == chosen[row["route"]]}

    # measure each source's gain
    by_route: dict[str, list[tuple[str, Gain]]] = defaultdict(list)
    for source, route in sorted(routes.items()):
        if counts[0][source]["spam"] != counts[1][source]["spam"]:
            raise ValueError(f"{source} enters the quality filter with a different count in each build")
        changed = variants[route][chosen[route]] if route in chosen else {}
        parts = []
        for stage, input_stage in FILTER_INPUTS.items():
            if stage in changed:
                parts.append(_filter_gain(stage, source, counts, (frozen_drops, loosened_drops)))
                continue
            frozen_dropped, loosened_dropped = (
                build[source][input_stage[3:]] - build[source][stage] for build in counts
            )
            if frozen_dropped != loosened_dropped:
                raise ValueError(
                    f"{stage} on {source} is unchanged on route {route!r} yet drops {frozen_dropped} and {loosened_dropped}"
                )
        by_route[route].append((source, Gain(*(sum(values) for values in zip(Gain(0.0, 0.0, 0.0), *parts)))))

    # build the pooled and per-source rows
    rows: list[dict[str, Any]] = []
    for route, measured in sorted(by_route.items()):
        pooled = Gain(*(sum(values) for values in zip(*(gain for _, gain in measured))))
        rows.append(_gain_row(route, "pooled", pooled, predicted_by.get((route, "pooled")), gate_passed))
        source_rows = [
            _gain_row(route, source, gain, predicted_by.get((route, source)), gate_passed) for source, gain in measured
        ]
        rows.extend(sorted(source_rows, key=lambda row: -row["good_gained"]))
    return rows


def judged_kept(
    sample: Iterable[dict[str, Any]], verdicts: dict[str, dict[str, Any]], sources: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Collect the verdicts on documents a draw took from a build's kept corpus, per source.

    Args:
        sample: Sample rows, each carrying `id`, `dataset` and its `cells`.
        verdicts: Judge verdicts by document id.
        sources: The selected sources; a sampled source outside them is skipped.

    Returns:
        Verdicts on the documents drawn as kept at `KEPT_STAGE`, keyed by source.

    Raises:
        KeyError: If a kept document of a selected source has no verdict.
    """
    kept: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unjudged = []
    for row in sample:
        is_kept = any(cell["stage"] == KEPT_STAGE and cell["decision"] == "kept" for cell in row["cells"])
        if not is_kept or row["dataset"] not in sources:
            continue
        if row["id"] not in verdicts:
            unjudged.append(row["id"])
            continue
        kept[row["dataset"]].append(verdicts[row["id"]])
    if unjudged:
        raise KeyError(f"kept documents {unjudged[:SHOWN_UNJUDGED]} ({len(unjudged)} in all) have no verdict")
    return kept


class Residual(NamedTuple):
    """A build's documents kept on one group, the bad documents among them, and that estimate's variance."""

    kept: int
    bad: float
    variance: float

    @property
    def rate(self) -> float:
        """The residual bad rate, bad documents over kept documents."""
        return self.bad / self.kept


def _source_residual(kept: int, verdicts: list[dict[str, Any]]) -> Residual:
    """Scale one source's judged kept documents to everything it keeps.

    Args:
        kept: Documents the source keeps at `KEPT_STAGE` in the build.
        verdicts: The judged documents drawn from them.

    Returns:
        The bad documents estimated among those kept, with the variance of
        that estimate at the Agresti-Coull adjusted share.
    """
    hits = sum(is_bad_text(verdict) for verdict in verdicts)
    adjusted = (hits + INTERVAL_Z**2 / 2) / (len(verdicts) + INTERVAL_Z**2)
    return Residual(kept, kept * hits / len(verdicts), kept**2 * adjusted * (1 - adjusted) / len(verdicts))


def _pooled_residuals(
    builds: dict[str, tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]],
) -> dict[str, tuple[Residual, dict[str, Residual]]]:
    """Estimate each build's residual bad documents per source and summed over its sources.

    Args:
        builds: Per build, its rows from `funnel_rows` and its judged kept
            documents from `judged_kept`.

    Returns:
        Per build, the sum over its sources, then each source's estimate.

    Raises:
        ValueError: If a source keeps documents in a build but none of them was judged.
    """
    estimates: dict[str, tuple[Residual, dict[str, Residual]]] = {}
    for build, (funnel, kept) in builds.items():
        per_source: dict[str, Residual] = {}
        for row in funnel:
            if row["source"] == "TOTAL" or not row[KEPT_STAGE]:
                continue
            if not kept.get(row["source"]):
                raise ValueError(f"{build} keeps {row[KEPT_STAGE]} documents of {row['source']} but none was judged")
            per_source[row["source"]] = _source_residual(row[KEPT_STAGE], kept[row["source"]])
        estimates[build] = (Residual(*(sum(values) for values in zip(*per_source.values()))), per_source)
    return estimates


def residual_rows(
    builds: dict[str, tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]],
) -> list[dict[str, Any]]:
    """Estimate the share of bad text among the documents each build keeps, per source and weighted by volume.

    Args:
        builds: Per build, in the order rows are wanted, its rows from
            `funnel_rows` and its judged kept documents from `judged_kept`.

    Returns:
        Every build's volume-weighted row first, then one row per source with
        the builds side by side. A source row carries its share's Wilson
        interval; a weighted row sums each source's kept documents times its
        judged bad share, with a 95% normal-approximation interval from the
        Agresti-Coull variances of the shares, each scaled by the source's
        kept documents squared.
    """
    # one volume-weighted row per build
    estimates = _pooled_residuals(builds)
    rows: list[dict[str, Any]] = []
    for build, (pooled, _) in estimates.items():
        margin = INTERVAL_Z * math.sqrt(pooled.variance) / pooled.kept
        rows.append(
            {
                "build": build,
                "source": "pooled",
                "kept": pooled.kept,
                "judged": sum(len(verdicts) for verdicts in builds[build][1].values()),
                "bad_rate": round(pooled.rate, 4),
                "bad_rate_low": round(pooled.rate - margin, 4),
                "bad_rate_high": round(pooled.rate + margin, 4),
                "good_kept": round(pooled.kept - pooled.bad),
            }
        )

    # one row per source and build
    sources = sorted({source for _, per_source in estimates.values() for source in per_source})
    for source in sources:
        for build, (_, per_source) in estimates.items():
            if source not in per_source:
                continue
            estimate, verdicts = per_source[source], builds[build][1][source]
            low, high = wilson(sum(is_bad_text(verdict) for verdict in verdicts), len(verdicts))
            rows.append(
                {
                    "build": build,
                    "source": source,
                    "kept": estimate.kept,
                    "judged": len(verdicts),
                    "bad_rate": round(estimate.rate, 4),
                    "bad_rate_low": round(low, 4),
                    "bad_rate_high": round(high, 4),
                    "good_kept": round(estimate.kept - estimate.bad),
                }
            )
    return rows


def residual_rise_rows(
    builds: dict[str, tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]],
    gate_passed: dict[str, bool],
) -> list[dict[str, Any]]:
    """Compare each build's volume-weighted residual bad rate and good text kept with the baseline's (D17).

    Args:
        builds: As for `residual_rows`, holding `BASELINE_BUILD`.
        gate_passed: Per build other than the baseline, whether its judge run
            passed the agreement gate (D3).

    Returns:
        One row per build other than the baseline: how far its rate rises
        above the baseline's, with a 95% interval from the two builds'
        variances added, as independent draws; the good documents it keeps
        beyond the baseline's; and whether it answers D17 yes, keeping more
        good text unless the rise's whole interval lies above `MAX_BAD_RATE_RISE`.

    Raises:
        KeyError: If `builds` holds no baseline.
    """
    estimates = _pooled_residuals(builds)
    baseline = estimates[BASELINE_BUILD][0]
    rows: list[dict[str, Any]] = []
    for build, (pooled, _) in estimates.items():
        if build == BASELINE_BUILD:
            continue
        rise = pooled.rate - baseline.rate
        margin = INTERVAL_Z * math.sqrt(pooled.variance / pooled.kept**2 + baseline.variance / baseline.kept**2)
        good_gain = round(pooled.kept - pooled.bad) - round(baseline.kept - baseline.bad)
        rows.append(
            {
                "build": build,
                "bad_rate_rise": round(rise, 4),
                "bad_rate_rise_low": round(rise - margin, 4),
                "bad_rate_rise_high": round(rise + margin, 4),
                "good_kept_gained": good_gain,
                "meets_bar": good_gain > 0 and rise - margin <= MAX_BAD_RATE_RISE,
                "gate_passed": gate_passed[build],
            }
        )
    return rows


def read_documents(folder: Path) -> list[dict[str, Any]]:
    """Read every document in one source's stage folder.

    Args:
        folder: The source's folder under a stage, holding `*.jsonl.gz` shards.

    Returns:
        The documents, shard by shard in name order.
    """
    documents: list[dict[str, Any]] = []
    for shard in sorted(folder.glob("*.jsonl.gz")):
        with gzip.open(shard, "rt", encoding="utf-8") as handle:
            documents.extend(json.loads(line) for line in handle)
    return documents


def _repeats_per_text_id(documents: Iterable[dict[str, Any]]) -> int:
    """Count the documents past the first under each text id.

    Args:
        documents: Documents, each with `metadata.text_id`.

    Returns:
        How many documents share their text id with an earlier one.
    """
    documents = list(documents)
    return len(documents) - len({document["metadata"]["text_id"] for document in documents})


def copy_origin_rows(entering: list[dict[str, Any]], kept: set[str], finished: set[str]) -> list[dict[str, Any]]:
    """Sort one source's documents at exact dedup by where their copies come from.

    Per distinct text, every document past the first under one text id is
    the same record held again; every further text id the text is filed
    under adds one more drop. A text with no kept copy in the source was
    kept from another source. Among the kept documents, one past the first
    under its text id is a second text of one record, which differs from the
    first, so exact dedup cannot see it as a copy.

    Args:
        entering: The source's documents that reach exact dedup, each with
            `metadata.text_id`.
        kept: The ids exact dedup keeps.
        finished: The ids that reach the finished corpus.

    Returns:
        One row per origin with its document count, its share of the
        documents entering exact dedup, and how many reach the finished corpus
        (for second texts, those whose record still has another text there);
        the drops first, then the kept documents.
    """
    # group the entering documents by text
    by_text: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in entering:
        by_text[document["text"]].append(document)

    # count the drops by origin
    counts = dict.fromkeys((SAME_RECORD_DROP, OTHER_RECORD_DROP, OTHER_SOURCE_DROP), 0)
    for group in by_text.values():
        kept_copies = sum(1 for document in group if document["id"] in kept)
        if not kept_copies:
            counts[OTHER_SOURCE_DROP] += len(group)
            continue
        repeats = _repeats_per_text_id(group)
        counts[SAME_RECORD_DROP] += repeats
        counts[OTHER_RECORD_DROP] += len(group) - kept_copies - repeats

    # count the kept documents and their second texts
    kept_documents = [document for document in entering if document["id"] in kept]
    finished_documents = [document for document in kept_documents if document["id"] in finished]
    second_texts = _repeats_per_text_id(kept_documents)
    second_finished = _repeats_per_text_id(finished_documents)

    # list the origins, drops first
    rows = [(origin, n, 0) for origin, n in counts.items()]
    rows.append((FIRST_TEXT_KEPT, len(kept_documents) - second_texts, len(finished_documents) - second_finished))
    rows.append((SECOND_TEXT_KEPT, second_texts, second_finished))
    return [
        {
            "origin": origin,
            "documents": n,
            "share": round(n / len(entering), 4) if entering else 0.0,
            "finished_corpus": reached,
        }
        for origin, n, reached in rows
    ]


def figure_tables(tables_dir: Path, stem: str) -> tuple[list[dict[str, Any]], ...]:
    """Read back the committed tables the figures are drawn from.

    Args:
        tables_dir: The record's `tables/` folder.
        stem: The candidate config's stem, naming its tables.

    Returns:
        The losses, the two retention comparisons and the rises in residual
        bad rate, in `draw_figures` order.
    """
    names = (
        "curate-losses-by-source",
        "curate-retention-by-build-and-source",
        f"{stem}-retention-by-build-and-source",
        RESIDUAL_FIGURE,
    )
    return tuple(read_csv_values(tables_dir / f"{name}.csv") for name in names)


def read_csv_values(path: Path) -> list[dict[str, Any]]:
    """Read a CSV this script wrote, turning its numbers and booleans back into values.

    Args:
        path: File to read.

    Returns:
        One dict per row; an empty cell stays an empty string.
    """
    return [{key: _parse_cell(cell) for key, cell in row.items()} for row in read_csv(path)]


def _parse_cell(cell: str) -> Any:
    """The value `csv.DictWriter` wrote as this cell: a bool, an int, a float or the text itself."""
    if cell in ("True", "False"):
        return cell == "True"
    for kind in (int, float):
        try:
            return kind(cell)
        except ValueError:
            continue
    return cell


def draw_figures(
    figures_dir: Path,
    losses: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
    route_comparison: list[dict[str, Any]],
    rises: list[dict[str, Any]],
    stem: str,
) -> list[Path]:
    """Draw the record's figures from the tables `main` has already built.

    Args:
        figures_dir: Where the SVGs go.
        losses: Rows from `loss_rows`.
        comparison: Rows from `build_comparison_rows`.
        route_comparison: Rows from `route_comparison_rows`.
        rises: Rows from `residual_rise_rows`, the data table of Q1's figure.
        stem: The candidate config's stem, naming its figures.

    Returns:
        The paths written.
    """
    # import the plotting libraries here; they load only when figures are drawn
    import matplotlib.pyplot as plt
    from datachart.charts import BarChart, DumbbellChart, ForestChart
    from datachart.constants import BAR_MODE, EMPHASIS, LEGEND_LOCATION, LINE_STYLE, ORIENTATION, SHOW_GRID
    from datachart_themes.slm4ie import BASELINE, INK_MUTED

    # fixed clip-path ids keep a rerun on unchanged tables from changing the SVG
    plt.rcParams["svg.hashsalt"] = SVG_HASH_SALT
    figures_dir.mkdir(parents=True, exist_ok=True)

    # put the legend below; long labels would squeeze the plot
    def below(ncols: int) -> dict[str, Any]:
        return {"show_legend": True, "legend": {"location": LEGEND_LOCATION.OUTSIDE_BOTTOM, "ncols": ncols}}

    # losses by source; move sentence_dedup off PALETTE[5] (ink) so it stays distinct from the ink border
    figures: dict[str, Any] = {}
    parts = (*DROP_STAGES, "kept")
    figures["curate-losses-by-source"] = BarChart(
        [[{"label": row["source"], "y": row[part]} for row in reversed(losses)] for part in parts],
        title="Document losses per source",
        subtitle=[f"dropped by {stage.replace('_', ' ')}" for stage in DROP_STAGES] + ["kept"],
        xlabel="share of converted documents",
        ylabel="source",
        xmax=1.0,
        bar_mode=BAR_MODE.STACK,
        orientation=ORIENTATION.HORIZONTAL,
        style=[None] * (len(DROP_STAGES) - 1) + [{"plot_bar_color": INK_MUTED}, {"plot_bar_color": BASELINE}],
        figsize=FULL_WIDTH,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_RIGHT, "ncols": 1},
    )

    # retention change from the audit's build to the baseline build; the bars draw bottom up
    both = [row for row in comparison if row["change"] != ""]
    both.sort(key=lambda row: row["change"])
    figures["curate-retention-by-build-and-source"] = BarChart(
        [
            {
                "label": row["source"] + (" *" if row["doubled_in_audit"] else ""),
                "y": row["change"],
                "emphasis": EMPHASIS.HIGHLIGHT if row["source"] == "solar" else EMPHASIS.BACKGROUND,
            }
            for row in both
        ],
        title="Retention change per source",
        xlabel="change in share kept\n(baseline build minus\nearlier audit's build)",
        ylabel="source (* doubled in the audit's build)",
        orientation=ORIENTATION.HORIZONTAL,
        vspans={"xmin": -UNCHANGED_RETENTION, "xmax": UNCHANGED_RETENTION, "label": "within three points"},
        figsize=FULL_WIDTH,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_RIGHT, "ncols": 1},
    )

    # retention under routes: one block and one colour per route, largest rise first
    sources = [row for row in route_comparison if row["source"] != "TOTAL"]
    blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(sources, key=lambda row: -row["change"]):
        blocks[row["route"]].append(row)
    figures[f"{stem}-retention-by-build-and-source"] = DumbbellChart(
        [
            [
                {"label": row["source"], "start": row["retained_baseline"], "end": row["retained_candidate"]}
                for row in rows
            ]
            for rows in blocks.values()
        ],
        title="Retention under routes",
        subtitle=[ROUTE_NAMES.get(route, route) for route in blocks],
        start_name="baseline build",
        end_name="candidate-routes build",
        xlabel="share of converted documents kept",
        ylabel="source",
        xmin=0.0,
        xmax=ROUTES_AXIS_MAX,
        style={"plot_dumbbell_connector_color": BASELINE},
        # full width: 18 rows need more height than one column gives
        figsize=FULL_WIDTH,
        show_legend=True,
        # one route per legend pair, beside the plot; three pairs below would run past the edge
        legend={"location": LEGEND_LOCATION.OUTSIDE_RIGHT, "ncols": 1},
    )

    # rise in residual bad rate per build against the two-point bar, as a forest plot of signed intervals
    figures[RESIDUAL_FIGURE] = ForestChart(
        [
            {
                "label": f"{row['build']} build",
                "estimate": row["bad_rate_rise"],
                "low": row["bad_rate_rise_low"],
                "high": row["bad_rate_rise_high"],
                "emphasis": EMPHASIS.HIGHLIGHT if row["build"] == "loosened" else EMPHASIS.BACKGROUND,
            }
            for row in rises
        ],
        title="Rise in bad text",
        xlabel="rise in share of kept documents judged bad",
        ylabel="build",
        show_values=True,
        values_title="Rise [95% CI]",
        value_format="{x:+.3f}",
        vlines=[
            {"x": 0.0, "label": "no change", "style": {"plot_vline_style": LINE_STYLE.DOTTED}},
            {"x": MAX_BAD_RATE_RISE, "label": "bar: two points", "style": {"plot_vline_style": LINE_STYLE.DASHED}},
        ],
        show_grid=SHOW_GRID.X,
        figsize=ONE_COLUMN,
        **below(2),
    )
    figures[RESIDUAL_FIGURE].axes[0].set_xticks([-0.03, 0.0, 0.02, 0.05, 0.08])

    # save the figures
    claims = {RESIDUAL_FIGURE: Claim("Q1", RESIDUAL_QUANTITY, threshold=MAX_BAD_RATE_RISE)}
    full_width = {
        "curate-losses-by-source",
        "curate-retention-by-build-and-source",
        f"{stem}-retention-by-build-and-source",
    }
    written = []
    for name, figure in figures.items():
        path = figures_dir / f"{name}.svg"
        width = "full-width" if name in full_width else "one-column"
        save_figure(figure, path, claim=claims.get(name), width=width)
        written.append(path)
    return written


# ===============================
# Corpus helpers
# ===============================


def count_jsonl_rows(path: Path) -> int:
    """Count newline-delimited records in a `.jsonl` or `.jsonl.gz` file.

    Counts newline bytes over the raw (decompressed) stream in megabyte
    chunks, skipping per-line UTF-8 decoding — far faster at corpus scale,
    where a full backfill reads tens of millions of rows. Every JSONL
    record is newline-terminated, so a trailing newline is added when the
    final byte is not one (a file with no trailing newline still counts
    its last record).

    Args:
        path: Path to a plain or gzipped JSONL file.

    Returns:
        The number of rows (documents) in the file.
    """
    # count newline bytes chunk by chunk
    opener = gzip.open if path.suffix == ".gz" else open
    count = 0
    last = b"\n"
    with opener(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            count += chunk.count(b"\n")
            last = chunk[-1:]
    # a final record without a trailing newline still counts
    if last not in (b"\n", b""):
        count += 1
    return count


def count_source_documents(stage_dir: Path, workers: int = 10) -> dict[str, int]:
    """Count the documents each source holds in a stage's output.

    The corpus-wide dedup stages keep no per-source sentinel, so the funnel
    counts their output instead.

    Args:
        stage_dir: A stage folder holding one directory per source.
        workers: Shards counted at once.

    Returns:
        Documents per source.
    """
    # list the shards of every source
    folders = [folder for folder in sorted(stage_dir.iterdir()) if folder.is_dir()]
    shards = [(folder.name, shard) for folder in folders for shard in sorted(folder.glob("*.jsonl.gz"))]

    # count the rows of the shards in parallel
    counts: dict[str, int] = {folder.name: 0 for folder in folders}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (source, _), rows in zip(shards, pool.map(count_jsonl_rows, [shard for _, shard in shards])):
            counts[source] += rows
    return counts


def cached_source_counts(stage_dir: Path, cache: Path, workers: int = 10) -> dict[str, int]:
    """Count the documents each source holds in a stage's output, once per state of the stage.

    The count reads every shard, so it is written to `cache` with the stage's
    document digest and reused while the digest is unchanged.

    Args:
        stage_dir: A corpus-wide stage folder with a completed sentinel.
        cache: JSON file holding the counts and the digest they were taken at.
        workers: Shards counted at once.

    Returns:
        Documents per source.

    Raises:
        FileNotFoundError: If the stage has no completed sentinel with a document digest.
    """
    sentinel = read_sentinel(stage_dir)
    if sentinel is None or sentinel.document_digest is None:
        raise FileNotFoundError(f"no completed sentinel with a document digest at {stage_dir}")

    # reuse the cache while the digest is unchanged
    if cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("document_digest") == sentinel.document_digest:
            return cached["counts"]

    # recount and rewrite the cache
    print(f"counting {stage_dir} per source; this reads every shard")
    counts = count_source_documents(stage_dir, workers=workers)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"document_digest": sentinel.document_digest, "counts": counts}, indent=1))
    return counts


# ===============================
# Main function
# ===============================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments to parse; the process's own when None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Write the curation-thresholds record's tables and figures.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="This experiment's derived-data folder.")
    parser.add_argument("--pretrain-dir", type=Path, default=Path("data/curated"), help="The baseline corpus.")
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=None,
        help="The candidate build; defaults to --routes-config's output_dir.",
    )
    parser.add_argument("--routes-config", type=Path, default=ROUTES_CONFIG, help="The candidate build's config.")
    parser.add_argument(
        "--setting-changes", type=Path, default=SETTING_CHANGES, help="Setting changes tried on each route."
    )
    parser.add_argument("--datasets-config", type=Path, default=Path("configs/data/datasets.yaml"))
    parser.add_argument("--tables", type=Path, default=TABLES_DIR, help="Where the CSV tables are written.")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR, help="Where the SVG figures are written.")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="Shards read at once (exact-dedup counts, audit texts)."
    )
    parser.add_argument("--sample", type=Path, default=AUDIT_DATA / "interim" / "sample.jsonl", help="Judged sample.")
    parser.add_argument(
        "--verdicts",
        type=Path,
        default=AUDIT_DATA / "final" / "judge-verdicts-sample.jsonl",
        help="Judge verdicts on that sample.",
    )
    parser.add_argument(
        "--fresh-verdicts",
        type=Path,
        default=FRESH_VERDICTS,
        help="Judge verdicts on the fresh draw and the calibration documents, from one run.",
    )
    parser.add_argument("--loosened-config", type=Path, default=LOOSENED_CONFIG, help="The looser build's config.")
    parser.add_argument("--loosened-sample", type=Path, default=LOOSENED_SAMPLE, help="The third draw.")
    parser.add_argument(
        "--loosened-verdicts",
        type=Path,
        default=LOOSENED_VERDICTS,
        help="Judge verdicts on the third draw and the calibration documents, from one run.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Redraw the figures from the committed tables and stop; reads no build or verdicts.",
    )
    parser.add_argument(
        "--write-judge-input",
        type=Path,
        default=None,
        help="Write --judge-sample with the calibration documents spread through it to this file, then stop.",
    )
    parser.add_argument(
        "--judge-sample",
        type=Path,
        default=FRESH_SAMPLE,
        help="Draw --write-judge-input spreads the calibration documents through (third draw: sample-loosened.jsonl).",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Write the record's tables and figures and print the headline numbers."""
    args = parse_args()
    if args.write_judge_input:
        write_judge_input(args.judge_sample, args.write_judge_input)
        return
    if args.figures_only:
        stem = args.routes_config.stem
        for path in draw_figures(args.figures, *figure_tables(args.tables, stem), stem):
            print(f"wrote {path}")
        return

    # build the baseline funnel
    _, commits = scoped_counts(args.pretrain_dir)
    print(f"baseline corpus built at {', '.join(sorted(commits))}")

    access = read_access(args.datasets_config)
    exact_counts = cached_source_counts(
        args.pretrain_dir / COUNTED_STAGE, args.data_root / "interim" / "stage-counts.json", args.workers
    )
    funnel = funnel_rows(args.pretrain_dir, exact_counts, access)
    audit_funnel = read_csv(AUDIT_TABLES / "source-funnel.csv")
    losses = loss_rows(funnel)
    comparison = build_comparison_rows(funnel, audit_funnel)
    domains = domain_token_rows(funnel, audit_funnel)

    # print the baseline tokens by domain
    for row in domains:
        print(f"{row['domain']:14s}{row['tokens_estimated']:>16,d} tokens  clears KPI: {row['clears_kpi']}")

    # score the audit's drops
    verdicts = {verdict["id"]: verdict for verdict in read_jsonl(args.verdicts)}
    sources = {row["source"] for row in funnel if row["source"] != "TOTAL"}
    sample = read_jsonl(args.sample)
    precision = precision_rows(judged_drops(sample, verdicts, sources))
    for row in precision:
        if row["source"] == "pooled":
            print(
                f"{row['stage']:12s} target {row['target_precision']} ({row['target_call']})"
                f"  bad text {row['bad_text_precision']} ({row['bad_text_call']})  n={row['drops_judged']}"
            )

    # build the candidate funnel
    stem = args.routes_config.stem
    routes = read_routes(args.routes_config)
    candidate_dir = args.candidate_dir or Path(
        yaml.safe_load(args.routes_config.read_text(encoding="utf-8"))["output_dir"]
    )
    check_lock(candidate_dir, args.routes_config)
    _, candidate_commits = scoped_counts(candidate_dir)
    print(
        f"{stem} build matches {lock_path_for(args.routes_config).name}; built at {', '.join(sorted(candidate_commits))}"
    )
    candidate_cache = args.data_root / "interim" / f"{stem}-stage-counts.json"
    candidate = funnel_rows(
        candidate_dir, cached_source_counts(candidate_dir / COUNTED_STAGE, candidate_cache, args.workers), access
    )
    route_comparison = route_comparison_rows(funnel, candidate, routes)
    loss_changes = loss_change_rows(funnel, candidate, routes)
    candidate_domains = domain_token_rows(candidate, funnel, earlier="baseline")
    for row in candidate_domains:
        print(f"{stem}: {row['domain']:14s}{row['tokens_estimated']:>16,d} tokens  clears KPI: {row['clears_kpi']}")

    # re-apply the candidate's quality filter to the audit's quality drops
    openings = filter_drops(sample, verdicts, sources, "quality")
    texts_cache = args.data_root / "interim" / f"{stem}-audit-quality-drops.json"
    texts, changed = fetch_full_texts(candidate_dir / FILTER_INPUTS["quality"], openings, texts_cache, args.workers)
    filters = candidate_filters(args.routes_config, openings, "quality")
    refilter = refilter_rows(openings, texts, changed, verdicts, filters, routes)
    drop_rules = drop_rule_rows(openings, texts, verdicts, filters, routes)
    for row in refilter:
        if row["source"] == "pooled":
            print(
                f"{stem}: quality re-applied, {row['route']:16s} rescued {row['rescued']}/{row['reach_quality']}"
                f" (bad text {row['rescued_bad_text_precision']}), still dropped {row['still_dropped']}"
                f" target {row['target_precision']} ({row['target_call']})"
            )

    # trace the medical source's exact-dedup drops
    copy_origins = copy_origin_rows(
        read_documents(candidate_dir / SCOPED_STAGES[-1] / MEDICAL_SOURCE),
        {document["id"] for document in read_documents(candidate_dir / COUNTED_STAGE / MEDICAL_SOURCE)},
        {document["id"] for document in read_documents(candidate_dir / CORPUS_STAGES[0] / MEDICAL_SOURCE)},
    )
    for row in copy_origins:
        print(f"{stem}: {MEDICAL_SOURCE} {row['origin']:45s}{row['documents']:>8,d}")

    # check the fresh judge run against the person
    fresh_verdicts = {verdict["id"]: verdict for verdict in read_jsonl(args.fresh_verdicts)}
    agreement = agreement_rows(read_jsonl(CALIBRATION_LABELS), fresh_verdicts)
    for row in agreement:
        print(
            f"{stem}: fresh judge vs person, {row['test']:12s} kappa {row['kappa']:.3f}  raw {row['raw_agreement']:.3f}"
        )
    if not agreement[0]["passes_gate"]:
        print(f"{stem}: WARNING the fresh judge run fails the agreement gate; its clause calls are not findings (D3)")

    # score the fresh draw's drops
    candidate_sources = {row["source"] for row in candidate if row["source"] != "TOTAL"}
    fresh_sample = read_jsonl(FRESH_SAMPLE)
    fresh_drops = judged_drops(fresh_sample, fresh_verdicts, candidate_sources)
    fresh_precision = precision_rows(fresh_drops)
    clauses = clause_rows(fresh_precision, agreement[0]["passes_gate"])
    for row in clauses:
        print(f"{stem}: fresh {row['clause']} {row['call']:12s} lowest {row['lowest_rate']} at {row['lowest_at']}")
    trade_off = trade_off_rows(candidate, fresh_drops, agreement[0]["passes_gate"])
    for row in trade_off:
        if row["source"] == "pooled":
            print(
                f"{stem}: fresh {row['stage']:11s} dropped {row['dropped']:>11,d}  bad removed {row['bad_removed']:>11,d}"
                f"  good lost {row['good_lost']:>11,d}"
            )

    # merge both samples' verdicts (D13); a twice-judged document keeps its fresh one
    both_verdicts = {**verdicts, **fresh_verdicts}
    gate_passed = agreement[0]["passes_gate"]
    fresh_ids = {row["id"] for row in fresh_sample}
    rule_trade_off: list[dict[str, Any]] = []
    stage_openings: dict[str, dict[str, dict[str, str]]] = {}
    stage_texts: dict[str, dict[str, str]] = {}
    for stage in FILTER_INPUTS:
        # merge the drops of both samples and fetch their full text
        stage_openings[stage] = merge_drops(
            filter_drops(sample, verdicts, candidate_sources, stage),
            filter_drops(fresh_sample, fresh_verdicts, candidate_sources, stage),
        )
        stage_cache = args.data_root / "interim" / f"{stem}-judged-{stage}-drops.json"
        stage_texts[stage], _ = fetch_full_texts(
            candidate_dir / FILTER_INPUTS[stage], stage_openings[stage], stage_cache, args.workers
        )
        stage_filters = candidate_filters(args.routes_config, stage_openings[stage], stage)
        stage_rows = rule_trade_off_rows(
            stage,
            stage_openings[stage],
            stage_texts[stage],
            both_verdicts,
            fresh_ids,
            stage_filters,
            candidate,
            gate_passed,
        )
        for row in stage_rows[:PRINTED_RULE_ROWS]:
            print(
                f"{stem}: {stage:11s}{row['source']:16s}{row['failed_rules']:40s} good lost {row['good_lost']:>9,d}"
                f"  bad removed {row['bad_removed']:>9,d}"
            )
        rule_trade_off += stage_rows

    # try the setting changes on the judged drops
    variants = read_setting_changes(args.setting_changes)
    outcomes = rescue_outcomes(
        args.routes_config,
        variants,
        routes,
        stage_openings,
        stage_texts,
        args.workers,
    )
    setting_changes = setting_change_rows(outcomes, routes, both_verdicts, candidate, gate_passed)
    for row in setting_changes:
        if row["source"] == "pooled":
            print(
                f"{args.setting_changes.stem}: {row['route']:17s}{row['change']:28s} good {row['good_gained']:>10,d}"
                f"  bad {row['bad_gained']:>10,d}  {row['call']}"
            )

    # score the looser build against the prediction
    loosened_stem = args.loosened_config.stem
    loosened_dir = Path(yaml.safe_load(args.loosened_config.read_text(encoding="utf-8"))["output_dir"])
    check_lock(loosened_dir, args.loosened_config)
    loosened_cache = args.data_root / "interim" / f"{loosened_stem}-stage-counts.json"
    loosened = funnel_rows(
        loosened_dir, cached_source_counts(loosened_dir / COUNTED_STAGE, loosened_cache, args.workers), access
    )
    loosened_verdicts = {verdict["id"]: verdict for verdict in read_jsonl(args.loosened_verdicts)}
    loosened_agreement = agreement_rows(read_jsonl(CALIBRATION_LABELS), loosened_verdicts)
    loosened_gate = loosened_agreement[0]["passes_gate"]
    for row in loosened_agreement:
        print(f"{loosened_stem}: judge vs person, {row['test']:12s} kappa {row['kappa']:.3f}")
    loosened_sample = read_jsonl(args.loosened_sample)
    loosened_drops = judged_drops(loosened_sample, loosened_verdicts, candidate_sources)
    loosened_trade_off = trade_off_rows(loosened, loosened_drops, loosened_gate)
    gains = gain_rows(
        candidate, loosened, fresh_drops, loosened_drops, routes, variants, setting_changes, loosened_gate
    )
    for row in gains:
        if row["source"] == "pooled":
            print(
                f"{loosened_stem}: {row['route']:17s} good {row['good_gained']:>10,d}"
                f" (predicted {row['predicted_good_gained']!s:>8})  bad {row['bad_gained']:>10,d}"
                f" [{row['bad_gained_low']:,d}, {row['bad_gained_high']:,d}]"
                f" (predicted {row['predicted_bad_gained']!s:>8})"
            )

    # estimate each build's residual bad rate; the baseline uses the audit's draw (D17)
    kept_builds = {
        BASELINE_BUILD: (funnel, judged_kept(sample, verdicts, sources)),
        "frozen": (candidate, judged_kept(fresh_sample, fresh_verdicts, candidate_sources)),
        "loosened": (loosened, judged_kept(loosened_sample, loosened_verdicts, candidate_sources)),
    }
    residuals = residual_rows(kept_builds)
    residual_rises = residual_rise_rows(kept_builds, {"frozen": gate_passed, "loosened": loosened_gate})
    for row in residuals:
        if row["source"] == "pooled":
            print(
                f"residual bad rate: {row['build']:9s} {row['bad_rate']:.4f} [{row['bad_rate_low']:.4f},"
                f" {row['bad_rate_high']:.4f}]  good kept {row['good_kept']:>12,d}"
            )
    for row in residual_rises:
        print(
            f"residual bad rate: {row['build']:9s} rise {row['bad_rate_rise']:+.4f} [{row['bad_rate_rise_low']:+.4f},"
            f" {row['bad_rate_rise_high']:+.4f}]  good kept gained {row['good_kept_gained']:>12,d}"
            f"  meets bar {row['meets_bar']}"
        )

    # write the tables and figures
    written = [
        write_csv(args.tables / "residual-bad-rate-by-build-and-source.csv", residuals),
        write_csv(args.tables / "residual-bad-rate-rise-by-build.csv", residual_rises),
        write_csv(args.tables / f"{loosened_stem}-judge-agreement-with-person-by-test.csv", loosened_agreement),
        write_csv(
            args.tables / f"{loosened_stem}-bad-removed-and-good-lost-by-filter-and-source.csv", loosened_trade_off
        ),
        write_csv(args.tables / f"{loosened_stem}-good-and-bad-gained-by-route-and-source.csv", gains),
        write_csv(args.tables / f"{stem}-documents-by-source.csv", candidate),
        write_csv(args.tables / f"{stem}-retention-by-build-and-source.csv", route_comparison),
        write_csv(args.tables / f"{stem}-loss-change-by-stage-and-source.csv", loss_changes),
        write_csv(args.tables / f"{stem}-tokens-by-domain.csv", candidate_domains),
        write_csv(args.tables / f"{stem}-audit-quality-refilter-by-route-and-source.csv", refilter),
        write_csv(args.tables / f"{stem}-audit-quality-drops-by-rule-and-source.csv", drop_rules),
        write_csv(args.tables / f"{stem}-medical-exact-dedup-documents-by-copy-origin.csv", copy_origins),
        write_csv(args.tables / f"{stem}-fresh-judge-agreement-with-person-by-test.csv", agreement),
        write_csv(args.tables / f"{stem}-fresh-precision-by-filter-and-source.csv", fresh_precision),
        write_csv(args.tables / f"{stem}-fresh-hypothesis-calls-by-clause.csv", clauses),
        write_csv(args.tables / f"{stem}-fresh-bad-removed-and-good-lost-by-filter-and-source.csv", trade_off),
        write_csv(args.tables / f"{stem}-judged-bad-removed-and-good-lost-by-rule-and-source.csv", rule_trade_off),
        write_csv(
            args.tables / f"{args.setting_changes.stem}-good-and-bad-kept-by-change-and-source.csv", setting_changes
        ),
        write_csv(args.tables / "curate-documents-by-source.csv", funnel),
        write_csv(args.tables / "curate-losses-by-source.csv", losses),
        write_csv(args.tables / "curate-retention-by-build-and-source.csv", comparison),
        write_csv(args.tables / "curate-tokens-by-domain.csv", domains),
        write_csv(args.tables / "dataset-corpus-statistics.csv", corpus_dataset_rows(funnel)),
        write_csv(args.tables / "audit-precision-by-filter-and-source.csv", precision),
    ]
    # draw the figures from the tables just written, as --figures-only does
    written += draw_figures(args.figures, *figure_tables(args.tables, stem), stem)
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
