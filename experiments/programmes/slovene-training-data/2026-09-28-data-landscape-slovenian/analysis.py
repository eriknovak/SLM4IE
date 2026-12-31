"""Build the open Slovene data landscape catalogue and its per-domain supply tables.

The survey's evidence is one JSON file per searched source family under
`data/experiments/data/data-landscape-slovenian/raw/`, each a list of rows on the
schema fixed in the record's D4. This script merges them into the committed
catalogue, flags what the project already downloads, reads how each dataset's
Slovene text came to exist, scores each row against KPI 2 and KPI 4, and
aggregates per domain under the three access filters of D8.

Run it from anywhere; `--mlflow` also records the pass as a lineage run in the
experiment's MLflow experiment, with the tables and figures as artifacts:

    uv run --group analysis python experiments/programmes/slovene-training-data/2026-09-28-data-landscape-slovenian/analysis.py [--mlflow]

`--figures-only` redraws the figures from the committed tables alone, without
the raw evidence files, as the full run does once its tables are written.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from datachart.charts import BarChart, ScatterChart
from datachart.config import config as chart_theme
from datachart.constants import AXIS_SCALE, BAR_MODE, EMPHASIS, LEGEND_LOCATION, ORIENTATION, SHOW_GRID, SORT

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))
from create_assets import FULL_WIDTH, ONE_COLUMN, Claim, save_figure, save_table  # noqa: E402  # path set above

from slm4ie.utils import mlflow as ml  # noqa: E402

# ===============================
# Defaults
# ===============================

MLFLOW_EXPERIMENT = "slm4ie/data/data-landscape-slovenian"

HERE = Path(__file__).resolve().parent
ROOT = EXPERIMENTS.parent
RAW_DIR = ROOT / "data" / "experiments" / "data" / "data-landscape-slovenian" / "raw"
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"
REGISTRY = ROOT / "configs" / "data" / "datasets.yaml"
# What the pretraining build measured per registry source after curation.
CORPUS_STATISTICS = ROOT / "data" / "curated" / "07_statistics" / "aggregate.json"
# What size_medical_sources.py counted for the new native medical sources.
SIZES_TABLE = HERE / "tables" / "native-medical-sizes.csv"
# Each non-native row's provenance as read from its card or paper (M7).
PROVENANCE_CHECK = RAW_DIR / "provenance-check.json"

# One file per source family searched (D2), in the order that decides which
# copy of a dataset catalogued twice is kept: the repository that publishes it
# beats the aggregator that mirrors it.
FAMILY_FILES: list[tuple[str, str]] = [
    ("clarin-si", "clarin-si.json"),
    ("lindat", "lindat.json"),
    ("zenodo", "zenodo.json"),
    ("huggingface", "huggingface.json"),
    ("huggingface", "huggingface-recheck.json"),
    ("medical-publishers", "medical-publishers.json"),
    ("elg", "elg.json"),
]

# The shared domain taxonomy (D5); the headline science figure is scientific + academic.
DOMAINS: list[str] = [
    "medical",
    "scientific",
    "academic",
    "legal",
    "news",
    "parliamentary",
    "encyclopedic",
    "forum/social",
    "general-web",
    "finance",
    "other",
]
KPI2_DOMAINS: tuple[str, ...] = ("medical", "scientific", "academic")
# The Predictions' domains, each the taxonomy domains it spans; a row counts once.
CLAUSE_DOMAINS: list[tuple[str, tuple[str, ...]]] = [
    ("medicine", ("medical",)),
    ("science", ("scientific", "academic")),
]

# What each access filter of D8 admits: what anyone can download, what a
# registered researcher can, and what exists at all.
ACCESS_FILTERS: list[tuple[str, tuple[str, ...]]] = [
    ("open", ("open",)),
    ("open+login", ("open", "login")),
    ("all", ("open", "login", "gated", "not_downloadable")),
]

# Annotation types that make a row a source of information-extraction examples
# rather than of pretraining text (D7's second reading of KPI 2).
IE_ANNOTATIONS: tuple[str, ...] = ("IE spans", "IE spans,labels", "labels")

# How a dataset's Slovene text came to exist (D11), read off the name and notes.
# `generated` is tested first: a set that was translated and then automatically
# annotated is machine output either way.
GENERATED_TERMS: tuple[str, ...] = (
    r"synthetic",
    r"generated",
    r"instruction[- ]following",
    r"instruct\b",
    r"\bsft\b",
    r"auto(matically)?[- ]annotat",
    r"\bllm\b",
    r"\bgpt\b",
)
TRANSLATED_TERMS: tuple[str, ...] = (
    r"translat",
    r"parallel corpus",
    r"parallel translation",
    r"bilingual",
    r"\btmx\b",
    r"\bmt\b",
)

# A checked provenance class, folded into the three-way reading the Predictions use.
PROVENANCE_OF_CLASS: dict[str, str] = {
    "native": "native",
    "human_translated": "translated",
    "machine_translated": "translated",
    "mixed": "translated",
    "bilingual_resource": "translated",
    "synthetic": "generated",
}
PROVENANCE_CLASSES: list[str] = [*PROVENANCE_OF_CLASS, "unchecked"]

# Short axis labels for translation systems whose model ids run long.
SYSTEM_LABELS: dict[str, str] = {"facebook/mbart-large-50-many-to-many-mmt": "mBART-50"}

# The sizing pass's basis, as the catalogue's `words_basis` records it (D6).
SIZE_BASIS: dict[str, str] = {"full": "counted", "partial": "partial", "sampled": "sampled"}

TOKENS_PER_WORD = 2.0  # D6: an estimate until the project tokenizer exists
KPI2_EXAMPLES = 10_000
KPI4_TOKENS = 500_000
PERCENT = 100

# F1's figure: open documents by provenance, its data table beside it
NATIVE_SHARE_FIGURE = "documents-by-domain-and-provenance"
NATIVE_SHARE_CLAIM = Claim("H2", "share of open documents by provenance")
# F2's figure reads H2: native documents outside the registry against KPI 2
CLAUSE_FIGURE = "new-native-documents-by-domain-and-access"
CLAUSE_CLAIM = Claim("H2", "native documents outside the registry", threshold=KPI2_EXAMPLES)
# the clause figure's log axis starts a decade under KPI 2, so every bar shows
CLAUSE_AXIS_FLOOR = 1_000
CLAUSE_AXIS_CEILING = 2_000_000
CLAUSE_AXIS_TICKS: list[int] = [1_000, 10_000, 100_000, 1_000_000]

# the three provenance readings in stacking order, each with its legend name;
# the palette's first three colours follow this order, so blue is always native
PROVENANCE_SERIES: list[tuple[str, str]] = [
    ("native", "native"),
    ("translated", "translated"),
    ("generated", "machine-generated"),
]
# palette slots by meaning, so a colour keeps it across figures: blue native,
# green translated, rust for medicine wherever it is a series of its own
NATIVE_COLOUR, TRANSLATED_COLOUR, MEDICAL_COLOUR = 0, 1, 3
# value labels drawn as text, not as haloed outlines the report cannot style
TEXT_VALUES = {"plot_value_halo_width": 0}
# count suffixes for the short totals beside each domain name
COUNT_SUFFIXES: list[tuple[int, str]] = [(1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")]

CATALOGUE_COLUMNS: list[str] = [
    "name",
    "url",
    "licence",
    "access",
    "languages",
    "domains",
    "documents",
    "documents_counted",
    "words",
    "words_basis",
    "words_corpus",
    "documents_corpus",
    "tokens_estimated",
    "size_verified",
    "annotation",
    "length_class",
    "format",
    "provenance",
    "provenance_class",
    "provenance_checked",
    "source_language",
    "translation_system",
    "generator_model",
    "in_registry",
    "registry_key",
    "kpi2_fit",
    "kpi4_fit",
    "family",
    "mirrors",
    "notes",
]

# Registry entries fetched by hand, so they name no URL or Hub repo: matched on
# a fragment of the catalogue's own name for the same corpus instead.
REGISTRY_NAME_FRAGMENTS: dict[str, str] = {
    "gigafida22": "gigafida",
    "metafida10": "metafida",
    "slovenetrendi": "trendi",
}

# Registry entries the catalogue found at a different address than the one the
# project downloads from: the Hub repo that publishes the same corpus.
REGISTRY_REPO_ALIASES: dict[str, str] = {"statmt/cc100": "cc100"}

# ===============================
# Helper functions
# ===============================


def normalise(text: str) -> str:
    """Reduces a dataset name to a comparison key.

    Args:
        text: The name as the source catalogue prints it.

    Returns:
        The name lowercased with every non-alphanumeric character dropped.
    """
    return re.sub(r"[^a-z0-9]", "", text.lower())


def number(value: object) -> int | None:
    """Reads a count from a catalogue field that may be blank.

    Args:
        value: The field as read from the source JSON.

    Returns:
        The count, or None when the source reported none.
    """
    text = str(value or "").strip()
    return int(text) if text.isdigit() else None


def load_rows() -> list[dict[str, str]]:
    """Reads every source family's rows, tagged with the family it came from.

    Returns:
        Every catalogued row, in family order.

    Raises:
        FileNotFoundError: If a family's evidence file is missing from `RAW_DIR`.
    """
    rows: list[dict[str, str]] = []
    for family, filename in FAMILY_FILES:
        path = RAW_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"missing survey evidence: {path}")
        for row in json.loads(path.read_text(encoding="utf-8")):
            rows.append({**row, "family": family})
    return rows


def merge_duplicates(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Collapses datasets catalogued by more than one source family.

    The first row seen wins, because `FAMILY_FILES` is ordered publisher before
    aggregator; the duplicates only fill its blank fields and leave their URLs
    behind in `mirrors`, so nothing found is silently dropped.

    Args:
        rows: Rows from every family, in family order.

    Returns:
        One row per dataset, each carrying a `mirrors` field.
    """
    merged: dict[str, dict[str, str]] = {}
    for row in rows:
        key = normalise(row["name"])
        kept = merged.get(key)
        if kept is None:
            merged[key] = {**row, "mirrors": ""}
            continue
        for field, value in row.items():
            if str(value or "").strip() and not str(kept.get(field, "") or "").strip():
                kept[field] = value
        mirrors = [m for m in (kept["mirrors"], row["url"]) if m]
        kept["mirrors"] = " ".join(mirrors)
    return list(merged.values())


def registry_index() -> dict[str, set[str]]:
    """Collects, per registry entry, the identifiers a catalogue row can match.

    An entry is identified by its CLARIN or LINDAT handle or its Hugging Face
    repo, plus the Hub aliases of `REGISTRY_REPO_ALIASES`; the entries fetched
    by hand carry neither and are matched on the name instead, by
    `registry_match`.

    Returns:
        Registry key to the identifiers `row_keys` can produce for it.
    """
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["datasets"]
    index: dict[str, set[str]] = {key: set() for key in registry}
    for key, entry in registry.items():
        if entry.get("repo_id"):
            index[key].add(str(entry["repo_id"]).lower())
        for url in entry.get("urls") or []:
            index[key] |= url_keys(str(url))
    for repo, key in REGISTRY_REPO_ALIASES.items():
        if key in index:
            index[key].add(repo)
    return index


def registry_match(row: dict[str, str], index: dict[str, set[str]]) -> str | None:
    """Names the registry entry the project downloads this dataset under.

    Args:
        row: A merged catalogue row.
        index: The identifiers per entry, from `registry_index`.

    Returns:
        The registry key, or None when the project does not download it.
    """
    keys = row_keys(row)
    for key, identifiers in index.items():
        if keys & identifiers:
            return key
    name = normalise(row["name"])
    return next((key for fragment, key in REGISTRY_NAME_FRAGMENTS.items() if fragment in name), None)


def survey_sizes() -> dict[str, dict[str, str]]:
    """Reads what the sizing pass counted for the new native medical sources.

    Returns:
        Normalised catalogue name to its line of the sizes table; empty until
        `size_medical_sources.py` has run.
    """
    if not SIZES_TABLE.exists():
        return {}
    with SIZES_TABLE.open(encoding="utf-8") as handle:
        return {normalise(r["catalogue_name"]): r for r in csv.DictReader(handle)}


def provenance_checks() -> dict[str, dict[str, str]]:
    """Reads the checked provenance of the rows the keyword reading marked non-native.

    Returns:
        Normalised catalogue name to its checked entry; empty until the check exists.
    """
    if not PROVENANCE_CHECK.exists():
        return {}
    return {normalise(c["name"]): c for c in json.loads(PROVENANCE_CHECK.read_text(encoding="utf-8"))}


def corpus_counts() -> dict[str, dict[str, int]]:
    """Reads what the pretraining build measured for each registry source.

    Returns:
        Registry key to its curated `doc_count` and `word_count`; empty when
        the build's statistics stage has not run.
    """
    if not CORPUS_STATISTICS.exists():
        return {}
    return json.loads(CORPUS_STATISTICS.read_text(encoding="utf-8"))["by_dataset"]


def url_keys(url: str) -> set[str]:
    """Extracts the identifiers a URL carries for registry matching.

    Args:
        url: A dataset landing page, download link, or Hub URL.

    Returns:
        The handle and Hub repo found in the URL; empty when it carries neither.
    """
    keys: set[str] = set()
    handle = re.search(r"(?:11356|11234)/\d+", url)
    if handle:
        keys.add(handle.group(0))
    repo = re.search(r"huggingface\.co/datasets/([\w.-]+/[\w.-]+)", url)
    if repo:
        keys.add(repo.group(1).lower())
    statmt = re.search(r"data\.statmt\.org/(cc-100)", url)
    if statmt:
        keys.add(statmt.group(1))
    return keys


def row_keys(row: dict[str, str]) -> set[str]:
    """Extracts the identifiers a catalogue row offers for registry matching.

    Args:
        row: A merged catalogue row.

    Returns:
        Identifiers from the row's own URL, its mirrors, and its name.
    """
    keys: set[str] = {normalise(row["name"])}
    for url in [row["url"], *str(row.get("mirrors", "")).split()]:
        keys |= url_keys(url)
    return keys


def provenance(row: dict[str, str]) -> str:
    """Says how the Slovene text in a dataset came to exist.

    The hypothesis asks whether open sources cover the KPIs *without* synthetic
    data, so a document count means little until machine output and translation
    are separated from prose written in Slovene. The reading comes from what the
    source says about itself, in the name and the notes, and never from the
    domain or the size.

    Args:
        row: A merged catalogue row.

    Returns:
        `generated` for machine-written or automatically annotated text,
        `translated` for text carried into Slovene from another language, and
        `native` for the rest, which is text written in Slovene.
    """
    text = f"{row['name']} {row.get('notes', '')}".lower()
    if any(re.search(term, text) for term in GENERATED_TERMS):
        return "generated"
    if row["annotation"] == "parallel" or any(re.search(term, text) for term in TRANSLATED_TERMS):
        return "translated"
    return "native"


def kpi_fit(row: dict[str, str]) -> tuple[str, str]:
    """Scores one row against KPI 2 and KPI 4.

    KPI 2 asks for more than 10k examples in medicine and in science, so it is
    scored only for rows carrying one of those domains. KPI 4 asks for more than
    500k tokens, read off the reported word count at `TOKENS_PER_WORD`. A size
    the source never reported is `unknown` rather than `no`, because D6 forbids
    reading a missing number as a small one.

    Args:
        row: A merged catalogue row.

    Returns:
        The KPI 2 and KPI 4 verdicts, each `yes`, `no`, `unknown`, or — for
        KPI 2 outside medicine and science — `n/a`.
    """
    domains = {d.strip() for d in str(row["domains"]).split(",") if d.strip()}
    documents, words = number(row["documents"]), number(row["words"])

    if not domains & set(KPI2_DOMAINS):
        kpi2 = "n/a"
    elif documents is None:
        kpi2 = "unknown"
    else:
        kpi2 = "yes" if documents >= KPI2_EXAMPLES else "no"

    if words is None:
        kpi4 = "unknown"
    else:
        kpi4 = "yes" if words * TOKENS_PER_WORD >= KPI4_TOKENS else "no"
    return kpi2, kpi4


def annotate(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Adds the derived catalogue columns to every row.

    A size the source reported is kept as reported. A row whose source
    reported none takes, in this order, what the sizing pass counted over its
    downloaded text (`words_basis` `counted`, or `sampled` when extrapolated
    from a sample) or what the pretraining build measured for a registry
    source (`corpus`) — each a count over downloaded text, the verification
    D6 asks for. `documents` takes the sizing pass's item count wherever it
    exists, since it counts in the unit the catalogue means and a publisher's
    figure may not; `documents_counted` carries it beside the result.

    Args:
        rows: Merged catalogue rows.

    Returns:
        The same rows, each with the registry, corpus, provenance, token and
        KPI columns filled in.
    """
    index = registry_index()
    measured = corpus_counts()
    surveyed = survey_sizes()
    checks = provenance_checks()
    annotated: list[dict[str, str]] = []
    for row in rows:
        key = registry_match(row, index)
        counts = measured.get(key or "", {})
        size = surveyed.get(normalise(row["name"]), {})
        candidates = [
            ("reported", number(row["words"])),
            (SIZE_BASIS.get(size.get("basis", ""), "counted"), number(size.get("words_estimated"))),
            ("corpus", number(counts.get("word_count"))),
        ]
        basis, words = next(((b, w) for b, w in candidates if w is not None), ("", None))
        # take the sizing pass's item count over the publisher's figure
        documents = number(size.get("items_total"))
        if documents is None:
            documents = number(row["documents"])
        sized = {
            **row,
            "words": words if words is not None else "",
            "documents": documents if documents is not None else "",
        }
        kpi2, kpi4 = kpi_fit(sized)
        check = checks.get(normalise(row["name"]), {})
        read = provenance(row)
        # an unchecked keyword-native row stays native; any other unchecked row says so
        klass = check.get("provenance_class") or ("native" if read == "native" else "unchecked")
        annotated.append(
            {
                **row,
                "documents": str(documents) if documents is not None else "",
                "documents_counted": str(size.get("items_total", "")),
                "words": str(words) if words is not None else "",
                "words_basis": basis,
                "words_corpus": str(counts.get("word_count", "")),
                "documents_corpus": str(counts.get("doc_count", "")),
                "tokens_estimated": str(int(words * TOKENS_PER_WORD)) if words is not None else "",
                "provenance": PROVENANCE_OF_CLASS[klass] if check else read,
                "provenance_class": klass,
                "provenance_checked": "yes" if check else "no",
                "source_language": check.get("source_language", ""),
                "translation_system": check.get("translation_system", ""),
                "generator_model": check.get("generator_model", ""),
                "in_registry": "yes" if key else "no",
                "registry_key": key or "",
                "kpi2_fit": kpi2,
                "kpi4_fit": kpi4,
            }
        )
    return annotated


def write_table(path: Path, columns: list[str], rows: Iterable[dict[str, object]]) -> None:
    """Writes one results table as CSV.

    Args:
        path: Destination file; its parent is created if missing.
        columns: Column order, also the set of fields written.
        rows: The rows to write, keyed by column name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def survey_statistics(raw: list[dict[str, str]], rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Counts, per source family, what it returned and what survived the merge.

    Args:
        raw: Every row as the families returned it, before merging.
        rows: The merged, annotated catalogue, Slovene and fallback rows together.

    Returns:
        One line per family plus a `total` line.
    """
    lines: list[dict[str, object]] = []
    for family in dict.fromkeys(f for f, _ in FAMILY_FILES):
        kept = [r for r in rows if r["family"] == family]
        lines.append(
            {
                "family": family,
                "rows_returned": sum(1 for r in raw if r["family"] == family),
                "rows_kept": len(kept),
                "rows_slovene": sum(1 for r in kept if r.get("part") != "B"),
                "rows_medical_other_languages": sum(1 for r in kept if r.get("part") == "B"),
                "rows_in_registry": sum(1 for r in kept if r["in_registry"] == "yes"),
            }
        )
    total = {"family": "total"}
    total.update({k: sum(int(line[k]) for line in lines) for k in lines[0] if k != "family"})
    return [*lines, total]


def verdict(total: int, threshold: int, uncounted: int) -> str:
    """Reads a per-domain total against a KPI threshold.

    A total that clears the threshold is `yes` however many sizes are missing,
    since the missing ones could only raise it. A total that falls short while
    the domain still holds datasets nobody sized is `unknown`, not `no` — D6
    forbids reading an unreported size as a small one.

    Args:
        total: What the sized datasets in the domain add up to.
        threshold: The KPI's threshold.
        uncounted: Datasets in the domain whose source reported no size.

    Returns:
        `yes`, `no`, or `unknown`.
    """
    if total >= threshold:
        return "yes"
    return "unknown" if uncounted else "no"


def summarise(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Totals the catalogue per domain under each access filter.

    Totals cover only the rows whose size the source reported; the two
    `datasets_without_*` columns say how much of the domain each total leaves
    out, and the verdicts read a shortfall behind missing sizes as `unknown`.

    Args:
        rows: The annotated Slovene catalogue.

    Returns:
        One entry per domain and access filter, in taxonomy order.
    """
    summary: list[dict[str, object]] = []
    for domain in DOMAINS:
        in_domain = [r for r in rows if domain in {d.strip() for d in str(r["domains"]).split(",")}]
        for label, admitted in ACCESS_FILTERS:
            selected = [r for r in in_domain if r["access"] in admitted]
            annotated_rows = [r for r in selected if r["annotation"] in IE_ANNOTATIONS]
            native_rows = [r for r in selected if r["provenance"] == "native"]
            words = sum(number(r["words"]) or 0 for r in selected)
            documents = sum(number(r["documents"]) or 0 for r in selected)
            annotated = sum(number(r["documents"]) or 0 for r in annotated_rows)
            native = sum(number(r["documents"]) or 0 for r in native_rows)
            tokens = int(words * TOKENS_PER_WORD)
            no_words = sum(1 for r in selected if number(r["words"]) is None)
            corpus_sized = sum(1 for r in selected if r["words_basis"] == "corpus")
            survey_sized = sum(1 for r in selected if r["words_basis"] in SIZE_BASIS.values())
            no_documents = sum(1 for r in selected if number(r["documents"]) is None)
            no_annotated = sum(1 for r in annotated_rows if number(r["documents"]) is None)
            no_native = sum(1 for r in native_rows if number(r["documents"]) is None)
            summary.append(
                {
                    "domain": domain,
                    "access_filter": label,
                    "datasets": len(selected),
                    "datasets_new": sum(1 for r in selected if r["in_registry"] == "no"),
                    "datasets_native": len(native_rows),
                    "datasets_without_word_count": no_words,
                    "datasets_sized_by_corpus": corpus_sized,
                    "datasets_sized_by_survey": survey_sized,
                    "datasets_without_document_count": no_documents,
                    "words": words,
                    "tokens_estimated": tokens,
                    "documents": documents,
                    "documents_native": native,
                    "annotated_examples": annotated,
                    "meets_kpi2_documents": verdict(documents, KPI2_EXAMPLES, no_documents),
                    "meets_kpi2_native": verdict(native, KPI2_EXAMPLES, no_native),
                    "meets_kpi2_annotated": verdict(annotated, KPI2_EXAMPLES, no_annotated),
                    "meets_kpi4_tokens": verdict(tokens, KPI4_TOKENS, no_words),
                }
            )
    return summary


def provenance_summary(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Counts datasets per checked provenance class, and machine-translated ones per system.

    Args:
        rows: The annotated Slovene catalogue.

    Returns:
        One line per provenance class, and one line per translation system
        behind the machine-translated and mixed rows.
    """
    classes = [
        {
            "provenance_class": klass,
            "datasets": sum(1 for r in rows if r["provenance_class"] == klass),
            "datasets_checked": sum(
                1 for r in rows if r["provenance_class"] == klass and r["provenance_checked"] == "yes"
            ),
            "documents": sum(number(r["documents"]) or 0 for r in rows if r["provenance_class"] == klass),
            "words": sum(number(r["words"]) or 0 for r in rows if r["provenance_class"] == klass),
        }
        for klass in PROVENANCE_CLASSES
    ]
    # a mixed row counts only when machine translation is part of the mix
    machine = [
        r
        for r in rows
        if r["provenance_class"] == "machine_translated"
        or (r["provenance_class"] == "mixed" and r["translation_system"] not in ("", "human"))
    ]
    systems = [
        {
            "translation_system": system,
            "datasets": len(named),
            "names": "; ".join(sorted(r["name"] for r in named)),
        }
        for system in sorted({r["translation_system"] or "unknown" for r in machine})
        for named in [[r for r in machine if (r["translation_system"] or "unknown") == system]]
    ]
    return classes, sorted(systems, key=lambda line: -int(line["datasets"]))


def clause_supply(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Totals what the Predictions count: native rows outside the registry.

    Each clause domain is read once per access filter, a row spanning two of
    its taxonomy domains counted once, so these totals are the ones H1 to H4
    are decided on.

    Args:
        rows: The annotated Slovene catalogue.

    Returns:
        One entry per clause domain and access filter.
    """
    lines: list[dict[str, object]] = []
    for name, spans in CLAUSE_DOMAINS:
        in_domain = [r for r in rows if set(spans) & {d.strip() for d in str(r["domains"]).split(",")}]
        for label, admitted in ACCESS_FILTERS:
            counted = [
                r
                for r in in_domain
                if r["access"] in admitted and r["provenance"] == "native" and r["in_registry"] == "no"
            ]
            documents = sum(number(r["documents"]) or 0 for r in counted)
            tokens = int(sum(number(r["words"]) or 0 for r in counted) * TOKENS_PER_WORD)
            no_documents = sum(1 for r in counted if number(r["documents"]) is None)
            no_words = sum(1 for r in counted if number(r["words"]) is None)
            lines.append(
                {
                    "domain": name,
                    "access_filter": label,
                    "datasets": len(counted),
                    "documents": documents,
                    "tokens_estimated": tokens,
                    "datasets_without_document_count": no_documents,
                    "datasets_without_word_count": no_words,
                    "meets_kpi2": verdict(documents, KPI2_EXAMPLES, no_documents),
                    "meets_kpi4": verdict(tokens, KPI4_TOKENS, no_words),
                }
            )
    return lines


def short_count(count: int) -> str:
    """Writes a count in three significant figures with a size suffix.

    Args:
        count: A document count.

    Returns:
        The count as `3.04M`, `269k` or `972`.
    """
    for size, suffix in COUNT_SUFFIXES:
        if count >= size:
            return f"{count / size:.3g}{suffix}"
    return str(count)


def palette(slot: int) -> str:
    """Reads one colour of the session theme's palette, by its slot.

    Args:
        slot: The colour's position in the theme's palette.

    Returns:
        The colour as a hex string.
    """
    return chart_theme["color_general_multiple"][slot]


def draw_native_share_figure(summary: list[dict[str, str]], rows: list[dict[str, str]]) -> None:
    """Draws each domain's open documents split by provenance, the figure F1 links.

    The figure carries H2's claim, so its data table is written first. The
    totals come from the catalogue and must agree with the supply table.

    Args:
        summary: The per-domain summary, as `supply-by-domain-and-access.csv` holds it.
        rows: The annotated Slovene catalogue, as `catalogue.csv` holds it.

    Raises:
        ValueError: If a domain's catalogue totals disagree with the supply table.
    """
    # total each domain's open documents per provenance
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    opened = {r["domain"]: r for r in summary if r["access_filter"] == "open"}
    shares = []
    for d in DOMAINS:
        in_domain = [
            r for r in rows if r["access"] == "open" and d in {x.strip() for x in str(r["domains"]).split(",")}
        ]
        counts = {
            p: sum(number(r["documents"]) or 0 for r in in_domain if r["provenance"] == p) for p, _ in PROVENANCE_SERIES
        }
        documents = sum(counts.values())
        if documents != int(opened[d]["documents"]) or counts["native"] != int(opened[d]["documents_native"]):
            raise ValueError(f"domain {d!r}: catalogue totals {counts} disagree with the supply table")
        line: dict[str, object] = {"domain": d, "documents": documents}
        line.update({f"documents_{p}": counts[p] for p, _ in PROVENANCE_SERIES})
        line.update(
            {f"{p}_share_percent": PERCENT * counts[p] / documents if documents else 0 for p, _ in PROVENANCE_SERIES}
        )
        shares.append(line)
    save_table(shares, TABLES_DIR / f"{NATIVE_SHARE_FIGURE}.csv")

    # stacked value labels collide, so only medicine's cited native share is given, in its row name
    names = {}
    for r in shares:
        names[r["domain"]] = f"{r['domain']} ({short_count(int(r['documents']))} docs"
        if r["domain"] == "medical":
            names[r["domain"]] += f", {float(r['native_share_percent']):.1f}% native"
        names[r["domain"]] += ")"

    # one series per provenance; medicine, F1's subject, has the highlighted edge
    series = [
        [
            {
                "label": names[r["domain"]],
                "y": r[f"{p}_share_percent"],
                "emphasis": EMPHASIS.HIGHLIGHT if r["domain"] == "medical" else None,
            }
            for r in shares
        ]
        for p, _ in PROVENANCE_SERIES
    ]
    save_figure(
        lambda: BarChart(
            series,
            title="Open documents by provenance",
            xlabel="share of open documents (%)",
            ylabel="domain (open documents)",
            subtitle=[name for _, name in PROVENANCE_SERIES],
            bar_mode=BAR_MODE.STACK,
            orientation=ORIENTATION.HORIZONTAL,
            sort=SORT.ASCENDING,
            sort_by=PROVENANCE_SERIES[0][1],
            show_legend=True,
            legend={"location": LEGEND_LOCATION.OUTSIDE_TOP, "ncols": len(PROVENANCE_SERIES)},
            xmin=0,
            xmax=PERCENT,
            figsize=FULL_WIDTH,
        ),
        FIGURES_DIR / f"{NATIVE_SHARE_FIGURE}.svg",
        claim=NATIVE_SHARE_CLAIM,
        width="full-width",
    )


def draw_clause_figure(clauses: list[dict[str, str]]) -> None:
    """Draws native documents outside the registry against KPI 2, the reading H2 is decided on.

    Args:
        clauses: The clause supply, as `supply-by-clause.csv` holds it.
    """
    # the clause's reading per domain and access filter, its data table first
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "domain": r["domain"],
            "access_filter": r["access_filter"],
            "datasets": int(r["datasets"]),
            "documents": int(r["documents"]),
            "datasets_without_document_count": int(r["datasets_without_document_count"]),
            "meets_kpi2": r["meets_kpi2"],
        }
        for r in clauses
    ]
    save_table(lines, TABLES_DIR / f"{CLAUSE_FIGURE}.csv")

    # filters loosen down each domain, so input order stays; the count rides in the row name, clear of the KPI line
    ordered = list(reversed(lines))
    labels = [f"{r['domain']}, {r['access_filter']} ({r['documents']:,})" for r in ordered]
    medicine = [{"x": r["documents"], "y": i} for i, r in enumerate(ordered) if r["domain"] == "medicine"]
    science = [{"x": r["documents"], "y": i} for i, r in enumerate(ordered) if r["domain"] != "medicine"]

    def build_clause_chart() -> Any:
        figure = ScatterChart(
            [medicine, science],
            subtitle=["medicine", "science"],
            title="New native documents",
            xlabel="documents (count, log scale)",
            ylabel="domain, access filter",
            scalex=AXIS_SCALE.LOG,
            xmin=CLAUSE_AXIS_FLOOR,
            xmax=CLAUSE_AXIS_CEILING,
            # plain ticks: the default powers of ten render as glyph outlines
            xticks=CLAUSE_AXIS_TICKS,
            xticks_format="{x:,.0f}",
            yticks=list(range(len(labels))),
            yticklabels=labels,
            ymin=-0.5,
            ymax=len(labels) - 0.5,
            vlines={"x": KPI2_EXAMPLES, "label": f"KPI 2: {KPI2_EXAMPLES:,} documents"},
            show_grid=SHOW_GRID.X,
            show_legend=True,
            legend={"location": LEGEND_LOCATION.UPPER_RIGHT},
            emphasis=[EMPHASIS.HIGHLIGHT, EMPHASIS.BACKGROUND],
            style=[{"plot_scatter_color": palette(NATIVE_COLOUR)}, None],
            figsize=ONE_COLUMN,
        )
        figure.axes[0].tick_params(axis="x", which="minor", length=0)
        return figure

    save_figure(
        build_clause_chart,
        FIGURES_DIR / f"{CLAUSE_FIGURE}.svg",
        claim=CLAUSE_CLAIM,
    )


def draw_provenance_figures(rows: list[dict[str, str]], systems: list[dict[str, str]]) -> None:
    """Draws the two provenance-check figures the record links.

    The first splits the checked rows by class into medical and other domains,
    since F6 is about where machine-made text gathers. The second counts the
    datasets involving machine translation that name each system, a dataset
    naming several systems counted once under each.

    Args:
        rows: The annotated Slovene catalogue, as `catalogue.csv` holds it.
        systems: One line per translation system, as `translation-systems.csv` holds it.
    """
    # split each checked class into medical and other domains
    checked = [r for r in rows if r["provenance_checked"] == "yes"]
    split: dict[str, list[dict[str, object]]] = {"medical": [], "other": []}
    for klass in PROVENANCE_CLASSES:
        in_class = [r for r in checked if r["provenance_class"] == klass]
        if not in_class:
            continue
        label = "found native" if klass == "native" else klass.replace("_", "-")
        is_medical = sum(1 for r in in_class if "medical" in r["domains"])
        split["medical"].append({"label": label, "y": is_medical})
        split["other"].append({"label": label, "y": len(in_class) - is_medical})

    # medicine keeps its own colour and the highlighted edge; the rest recede
    save_figure(
        lambda: BarChart(
            [split["medical"], split["other"]],
            title="Checked datasets by provenance class",
            xlabel="datasets (count)",
            ylabel="provenance class",
            subtitle=["medical", "other domains"],
            emphasis=[EMPHASIS.HIGHLIGHT, None],
            bar_mode=BAR_MODE.STACK,
            orientation=ORIENTATION.HORIZONTAL,
            sort=SORT.ASCENDING,
            show_legend=True,
            legend={"location": LEGEND_LOCATION.LOWER_RIGHT},
            xmin=0,
            style=[{"plot_bar_color": palette(MEDICAL_COLOUR)}, {"plot_bar_color": chart_theme["muted_color"]}],
            figsize=ONE_COLUMN,
        ),
        FIGURES_DIR / "datasets-by-provenance-class.svg",
    )

    # count each named system once per dataset that names it
    per_system: dict[str, int] = {}
    for line in systems:
        for system in str(line["translation_system"]).split(", "):
            label = SYSTEM_LABELS.get(system, system)
            per_system[label] = per_system.get(label, 0) + int(line["datasets"])
    save_table(
        [{"translation_system": s, "datasets": n} for s, n in per_system.items()],
        TABLES_DIR / "datasets-by-translation-system.csv",
    )

    # unknown recedes and Google Translate, F7's subject, is highlighted
    emphasis = {"unknown": EMPHASIS.BACKGROUND, "Google Translate": EMPHASIS.HIGHLIGHT}
    save_figure(
        lambda: label_receded_bar(
            BarChart(
                [{"label": s, "y": n, "emphasis": emphasis.get(s)} for s, n in per_system.items()],
                title="Translation systems named",
                xlabel="datasets naming the system (count)",
                ylabel="translation system",
                orientation=ORIENTATION.HORIZONTAL,
                sort=SORT.ASCENDING,
                show_values=True,
                value_format="{x:.0f}",
                xmin=0,
                style={"plot_bar_color": palette(TRANSLATED_COLOUR), **TEXT_VALUES},
                figsize=ONE_COLUMN,
            ),
            "unknown",
            per_system.get("unknown"),
        ),
        FIGURES_DIR / "datasets-by-translation-system.svg",
    )


def label_receded_bar(figure: Any, label: str, value: int | None) -> Any:
    """Writes the value label of a receded bar, which datachart leaves out, as the other bars' labels are written.

    Args:
        figure: A horizontal bar chart with value labels on its other bars.
        label: The row name of the receded bar.
        value: The bar's value; none leaves the figure as it is.

    Returns:
        The same figure.
    """
    if value is None:
        return figure

    # copy the place and the type of a drawn value label onto the receded row
    ax = figure.axes[0]
    rows = {tick.get_text(): y for tick, y in zip(ax.get_yticklabels(), ax.get_yticks(), strict=True)}
    drawn = next(text for text in ax.texts if hasattr(text, "xyann"))
    ax.annotate(
        f"{value:.0f}",
        (value, rows[label]),
        xytext=drawn.xyann,
        textcoords=drawn.anncoords,
        ha=drawn.get_ha(),
        va=drawn.get_va(),
        fontproperties=drawn.get_fontproperties(),
        color=drawn.get_color(),
        zorder=drawn.get_zorder(),
    )
    return figure


def draw_figures_from_tables() -> None:
    """Draws every figure the record links from the committed tables alone."""
    catalogue = read_table(TABLES_DIR / "catalogue.csv")
    draw_native_share_figure(read_table(TABLES_DIR / "supply-by-domain-and-access.csv"), catalogue)
    draw_clause_figure(read_table(TABLES_DIR / "supply-by-clause.csv"))
    draw_provenance_figures(catalogue, read_table(TABLES_DIR / "translation-systems.csv"))


def read_table(path: Path) -> list[dict[str, str]]:
    """Reads one committed results table, every cell as text.

    Args:
        path: The CSV file.

    Returns:
        One dict per row, keyed by column name.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def git_output(*args: str) -> str:
    """Runs one git query in the experiment folder's repository.

    Args:
        *args: The git subcommand and its arguments.

    Returns:
        The command's trimmed output, or an empty string outside a repository.
    """
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def log_lineage(rows: list[dict[str, str]], summary: list[dict[str, object]]) -> None:
    """Records this pass as a lineage run, with every table and figure as an artifact.

    The run is tagged the way `labflow:run` asks — tier, branch, base commit,
    type — so `labflow:analyze` can find it, and carries the catalogue's
    headline counts as metrics so the run list reads without opening files.

    Args:
        rows: The annotated Slovene catalogue.
        summary: The per-domain summary.
    """
    if not ml.ensure_experiment(MLFLOW_EXPERIMENT):
        print("mlflow unavailable; lineage not logged")
        return
    tags = {
        "tier": "tracked",
        "branch": git_output("rev-parse", "--abbrev-ref", "HEAD"),
        "base_commit": git_output("rev-parse", "--short", "HEAD"),
        "type": "lineage",
        "language": "sl",
    }
    medical = next(r for r in summary if r["domain"] == "medical" and r["access_filter"] == "open")
    with ml.mlflow_run("catalogue", tags=tags) as run:
        ml.log_params(
            {
                "families": len({f for f, _ in FAMILY_FILES}),
                "tokens_per_word": TOKENS_PER_WORD,
                "kpi2_examples": KPI2_EXAMPLES,
                "kpi4_tokens": KPI4_TOKENS,
            }
        )
        ml.log_metrics(
            {
                "datasets": len(rows),
                "datasets_new": sum(1 for r in rows if r["in_registry"] == "no"),
                "datasets_sized": sum(1 for r in rows if r["words_basis"]),
                "medical_documents_open": int(medical["documents"]),
                "medical_documents_native_open": int(medical["documents_native"]),
                "medical_tokens_open": int(medical["tokens_estimated"]),
            }
        )
        ml.log_artifacts(TABLES_DIR, artifact_path="tables")
        ml.log_artifacts(FIGURES_DIR, artifact_path="figures")
        print(f"mlflow run {run.info.run_id} in {MLFLOW_EXPERIMENT}")


# ===============================
# Main function
# ===============================


def main() -> None:
    """Builds every table and figure the record links, and optionally logs the pass."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mlflow", action="store_true", help="also record this pass as an MLflow lineage run")
    parser.add_argument(
        "--figures-only", action="store_true", help="redraw the figures from the committed tables and stop"
    )
    args = parser.parse_args()

    if args.figures_only:
        draw_figures_from_tables()
        print(f"figures -> {FIGURES_DIR}")
        return

    # build the catalogue
    raw = load_rows()
    rows = annotate(merge_duplicates(raw))
    slovene = [r for r in rows if r.get("part") != "B"]
    fallback = [r for r in rows if r.get("part") == "B"]

    # write the survey statistics and the catalogue tables
    statistics = survey_statistics(raw, rows)
    write_table(TABLES_DIR / "dataset-survey-rows-statistics.csv", list(statistics[0].keys()), statistics)
    write_table(TABLES_DIR / "catalogue.csv", CATALOGUE_COLUMNS, slovene)
    write_table(TABLES_DIR / "catalogue-medical-other-languages.csv", CATALOGUE_COLUMNS, fallback)

    # write the supply tables and draw the figures
    summary = summarise(slovene)
    clauses = clause_supply(slovene)
    classes, systems = provenance_summary(slovene)
    write_table(TABLES_DIR / "provenance-by-class.csv", list(classes[0].keys()), classes)
    write_table(TABLES_DIR / "translation-systems.csv", list(systems[0].keys()), systems)
    write_table(TABLES_DIR / "supply-by-clause.csv", list(clauses[0].keys()), clauses)
    write_table(TABLES_DIR / "supply-by-domain-and-access.csv", list(summary[0].keys()), summary)
    draw_figures_from_tables()

    # report and optionally log the pass
    print(f"catalogue: {len(slovene)} Slovene rows, {len(fallback)} medical rows in other languages")
    print(f"tables -> {TABLES_DIR}")
    print(f"figures -> {FIGURES_DIR}")
    if args.mlflow:
        log_lineage(slovene, summary)


if __name__ == "__main__":
    main()
