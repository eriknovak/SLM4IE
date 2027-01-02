"""Two-arm silver NER pipeline: annotate real Slovene documents and generate rare-label passages.

Subcommands:
    dry-run     Project API calls, tokens, and USD spend without sending requests.
    annotate    Annotate a JSONL/JSONL.GZ document split with one OpenRouter model.
    generate    Generate synthetic Slovene passages for rare SUK labels using train-only examples.
    score       Score one annotated silver file against human gold on strict, relaxed, and partial F1.
    select      Compare multiple validation silver files, apply Decision D2, and persist the winner.

Args:
    --models-config: Path to configs/models.yaml.
    --labels-config: Path to configs/evaluation/ner-labels.yaml.
    --entry: Task entry for label descriptions (default: ner/suk).
    --ledger-path: Persistent spend ledger enforcing the experiment-wide USD cap.

Example:
    uv run --group evaluation python silver_pipeline.py dry-run --variant all --input data/tasks/ner/suk/val.jsonl.gz

"""

import argparse
import gzip
import hashlib
import json
import logging
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

from openrouter_client import DryRunProjection, ModelSpec, OpenRouterClient, SpendGuard, load_model_specs
from slm4ie.evaluation.prompts import (
    MAX_WINDOW_CHARS,
    SYSTEM_PROMPT,
    USER_PROMPT,
    answer_schema,
    build_messages,
    load_label_descriptions,
    sentence_windows,
)
from slm4ie.evaluation.scoring import Counts, align_mentions, score_document
from slm4ie.utils.mlflow import (
    ensure_experiment,
    git_branch,
    git_commit,
    log_artifact,
    log_metrics,
    log_params,
    mlflow_run,
)
from slm4ie.utils.versioning import file_sha256

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
DEFAULT_MODELS_CONFIG = EXP_DIR / "configs" / "models.yaml"
DEFAULT_LABELS_CONFIG = REPO_ROOT / "configs" / "evaluation" / "ner-labels.yaml"
DEFAULT_LEDGER_PATH = REPO_ROOT / "data" / "experiments" / "silver-ner-slovenian" / "interim" / "spend-ledger.jsonl"
DEFAULT_ENTRY = "ner/suk"
MLFLOW_EXPERIMENT = "slm4ie/silver-ner-slovenian"
RARE_LABELS = ("MISC", "DERIV-PER")
MIN_GENERATED_WORDS = 40
DEDUP_SHINGLE_WORDS = 12
SNIPPET_CHARS = 500
FENCE = re.compile(r"^```[A-Za-z]*\s*\n?(.*?)\n?```$", re.DOTALL)

GENERATION_SYSTEM_PROMPT = (
    "You write natural, idiomatic native Slovene prose and annotate all named entities in it. "
    "You answer with JSON only."
)

GENERATION_USER_PROMPT = """Write one original, natural Slovene passage of 100 to 180 words (news, essay, encyclopedic, or cultural prose).
The passage MUST contain at least two distinct, natural occurrences of the target entity type `{target_label}`.
Annotate EVERY named entity in the passage across all five types below, not only `{target_label}`:

{descriptions}

Style examples from native Slovene text (do not copy these sentences or names):
{examples}

Rules:
- Write idiomatic native Slovene (not translated English) with varied topics and sentence structures.
- Copy each mention exactly as written in your passage, character for character, in the same inflected form.
- List every occurrence of every entity type ({label_names}) in reading order.

Answer with one JSON object of this shape and nothing else:
{{"text": "<your Slovene passage>", "mentions": [{{"text": "<mention>", "label": "<one of {label_names}>"}}]}}"""

# ===============================
# IO, parsing, and snippet helpers
# ===============================


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL or JSONL.GZ records from disk."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSON record to a JSONL file, creating parent folders if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def text_sha256(text: str) -> str:
    """Compute a 12-character SHA-256 hash of a text string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def prompt_hash(descriptions: Mapping[str, str], system_prompt: str, user_prompt: str) -> str:
    """Compute a stable 12-character SHA-256 hash over the actual prompt templates and label descriptions."""
    blob = json.dumps(
        {"system": system_prompt, "user": user_prompt, "descriptions": dict(descriptions)},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def parse_annotation_reply(answer: str, labels: Iterable[str]) -> tuple[list[dict[str, str]] | None, int, int]:
    """Parse an annotation reply and measure label validity independently of schema parsing.

    Returns:
        Tuple of (valid_mentions_or_None, total_mentions_in_reply, valid_label_mentions).
        `valid_mentions_or_None` is None only when JSON or object shape fails to parse.
    """
    allowed = set(labels)
    raw = answer.strip()
    fenced = FENCE.match(raw)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        decoded = json.loads(raw)
    except ValueError:
        return None, 0, 0

    if not isinstance(decoded, dict) or set(decoded) != {"mentions"} or not isinstance(decoded["mentions"], list):
        return None, 0, 0

    valid_mentions: list[dict[str, str]] = []
    total_mentions = 0
    valid_labels = 0
    for item in decoded["mentions"]:
        if not isinstance(item, dict) or set(item) != {"text", "label"}:
            return None, 0, 0
        text, label = item["text"], item["label"]
        if not isinstance(text, str) or not text or not isinstance(label, str):
            return None, 0, 0
        total_mentions += 1
        if label in allowed:
            valid_labels += 1
            valid_mentions.append({"text": text, "label": label})
    return valid_mentions, total_mentions, valid_labels


def generation_schema(labels: Iterable[str]) -> dict[str, Any]:
    """Build the JSON schema for the rare-label generation arm."""
    mention = {
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1}, "label": {"type": "string", "enum": list(labels)}},
        "required": ["text", "label"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 1},
            "mentions": {"type": "array", "items": mention},
        },
        "required": ["text", "mentions"],
        "additionalProperties": False,
    }


def parse_generated_answer(answer: str, labels: Iterable[str]) -> tuple[str, list[dict[str, str]]] | None:
    """Parse a generated passage and its mention list, returning None if off-schema."""
    allowed = set(labels)
    raw = answer.strip()
    fenced = FENCE.match(raw)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        decoded = json.loads(raw)
    except ValueError:
        return None

    if not isinstance(decoded, dict) or set(decoded) != {"text", "mentions"}:
        return None
    text = decoded["text"]
    raw_mentions = decoded["mentions"]
    if not isinstance(text, str) or not text.strip() or not isinstance(raw_mentions, list):
        return None

    mentions: list[dict[str, str]] = []
    for item in raw_mentions:
        if not isinstance(item, dict) or set(item) != {"text", "label"}:
            return None
        mention_text, label = item["text"], item["label"]
        if not isinstance(mention_text, str) or not mention_text or not isinstance(label, str) or label not in allowed:
            return None
        mentions.append({"text": mention_text, "label": label})
    return text.strip(), mentions


def extract_centered_snippet(doc: Mapping[str, Any], target_label: str, max_chars: int = SNIPPET_CHARS) -> str:
    """Extract a snippet up to max_chars centered around a verified target_label span."""
    text = str(doc.get("text", ""))
    target_spans = [s for s in (doc.get("spans") or []) if s.get("label") == target_label]
    if not target_spans or len(text) <= max_chars:
        return text[:max_chars]

    span = target_spans[0]
    span_start, span_end = int(span["start"]), int(span["end"])
    mid = (span_start + span_end) // 2
    half = max_chars // 2
    start = max(0, min(mid - half, len(text) - max_chars))
    end = min(len(text), start + max_chars)
    # guarantee the target span is never cut by the snippet window
    if span_start < start:
        start = span_start
        end = min(len(text), start + max_chars)
    elif span_end > end:
        end = span_end
        start = max(0, end - max_chars)
    return text[start:end].strip()


def word_shingles(text: str, width: int = DEDUP_SHINGLE_WORDS) -> set[tuple[str, ...]]:
    """Extract normalized lowercase word shingles for near-duplicate checks."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < width:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + width]) for i in range(len(words) - width + 1)}


def has_near_duplicate(text: str, forbidden_shingles: set[tuple[str, ...]], width: int = DEDUP_SHINGLE_WORDS) -> bool:
    """Return True if text shares any word shingle with forbidden_shingles."""
    if not forbidden_shingles:
        return False
    return bool(word_shingles(text, width=width) & forbidden_shingles)


# ===============================
# Arm 1: Annotate real documents
# ===============================


def annotate_documents(
    docs: Sequence[Mapping[str, Any]],
    client: OpenRouterClient,
    descriptions: Mapping[str, str],
    output_path: Path,
    max_window_chars: int = MAX_WINDOW_CHARS,
    max_parse_retries: int = 1,
) -> list[dict[str, Any]]:
    """Annotate real Slovene documents in sentence windows with provenance-checked resume."""
    labels = list(descriptions.keys())
    schema = answer_schema(labels)
    p_hash = prompt_hash(descriptions, SYSTEM_PROMPT, USER_PROMPT)

    # verify existing records match this model, variant, prompt hash, and source text before resuming
    existing: list[dict[str, Any]] = load_jsonl(output_path) if output_path.exists() else []
    docs_by_id = {str(doc["id"]): str(doc["text"]) for doc in docs}
    for rec in existing:
        if (
            rec.get("source") != "annotated"
            or rec.get("model") != client.spec.model
            or rec.get("variant") != client.spec.variant
        ):
            raise ValueError(
                f"Cannot resume {output_path}: saved provenance ({rec.get('variant')}/{rec.get('model')}) "
                f"does not match requested ({client.spec.variant}/{client.spec.model})"
            )
        if rec.get("prompt_hash") != p_hash:
            raise ValueError(f"Cannot resume {output_path}: prompt_hash {rec.get('prompt_hash')} != {p_hash}")
        rec_id = str(rec["id"])
        if rec_id in docs_by_id and rec.get("text") != docs_by_id[rec_id]:
            raise ValueError(f"Cannot resume {output_path}: source text changed for id '{rec_id}'")

    done_ids = {str(rec["id"]) for rec in existing}
    if existing and client.spend_guard.spent_usd == 0.0 and client.spend_guard.ledger_path is None:
        prior_spend = sum(float(rec.get("cost_usd") or 0.0) for rec in existing)
        if prior_spend > 0:
            client.spend_guard.record(prior_spend)

    results = list(existing)
    for doc in tqdm(docs, desc=f"Annotating ({client.spec.variant})"):
        doc_id = str(doc["id"])
        if doc_id in done_ids:
            continue

        text = str(doc["text"])
        windows = sentence_windows(text, max_chars=max_window_chars)
        spans: list[dict[str, Any]] = []
        unaligned: list[dict[str, Any]] = []
        input_tokens = output_tokens = cache_read_tokens = 0
        total_mentions = valid_label_mentions = 0
        cost_usd = seconds = 0.0
        all_parsed = True

        for window in windows:
            messages = build_messages(window.text, descriptions)
            parsed_mentions = None
            win_total = win_valid = 0
            for _ in range(max_parse_retries + 1):
                reply = client.chat(messages, schema)
                input_tokens += reply.input_tokens
                output_tokens += reply.output_tokens
                cache_read_tokens += reply.cache_read_tokens
                cost_usd += float(reply.cost_usd or 0.0)
                seconds += reply.seconds
                parsed_mentions, win_total, win_valid = parse_annotation_reply(reply.text, labels)
                if parsed_mentions is not None:
                    break

            if parsed_mentions is None:
                all_parsed = False
                continue

            total_mentions += win_total
            valid_label_mentions += win_valid
            alignment = align_mentions(window.text, parsed_mentions)
            for span in alignment.spans:
                spans.append(
                    {
                        "start": span["start"] + window.start,
                        "end": span["end"] + window.start,
                        "label": span["label"],
                    }
                )
            unaligned.extend(alignment.unaligned)

        record = {
            "id": doc_id,
            "text": text,
            "spans": spans if all_parsed else [],
            "unaligned": unaligned if all_parsed else [],
            "source": "annotated",
            "model": client.spec.model,
            "variant": client.spec.variant,
            "prompt_hash": p_hash,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cost_usd": cost_usd,
            "seed": client.spec.seed if client.spec.accepts_seed else None,
            "temperature": client.spec.temperature if client.spec.accepts_temperature else None,
            "seconds": seconds,
            "parsed": all_parsed,
            "returned_mentions": total_mentions,
            "valid_label_mentions": valid_label_mentions,
            "grounded_mentions": len(spans) if all_parsed else 0,
        }
        append_jsonl(output_path, record)
        results.append(record)
        done_ids.add(doc_id)

    return results


# ===============================
# Arm 2: Generate rare-label passages
# ===============================


def generate_rare_passages(
    target_label: str,
    count: int,
    train_docs_with_label: Sequence[Mapping[str, Any]],
    forbidden_val_test_texts: Sequence[str],
    client: OpenRouterClient,
    descriptions: Mapping[str, str],
    output_path: Path,
    exclude_generated_texts: Sequence[str] = (),
    seed: int = 13,
    examples_per_prompt: int = 3,
    max_attempts_factor: float = 1.8,
) -> list[dict[str, Any]]:
    """Generate synthetic Slovene passages containing target_label and annotated for all five labels.

    Raises:
        RuntimeError: If fewer than `count` valid passages are produced within max_attempts.
    """
    if target_label not in descriptions:
        raise ValueError(f"Unknown target_label '{target_label}'; expected one of {list(descriptions)}")
    if not train_docs_with_label:
        raise ValueError(f"No training documents provided for target_label '{target_label}'")

    labels = list(descriptions.keys())
    described = "\n".join(f"- {label}: {desc}" for label, desc in descriptions.items())
    schema = generation_schema(labels)
    p_hash = prompt_hash(descriptions, GENERATION_SYSTEM_PROMPT, GENERATION_USER_PROMPT)

    existing = load_jsonl(output_path) if output_path.exists() else []
    for rec in existing:
        if (
            rec.get("source") != "generated"
            or rec.get("target_label") != target_label
            or rec.get("model") != client.spec.model
            or rec.get("variant") != client.spec.variant
            or rec.get("prompt_hash") != p_hash
        ):
            raise ValueError(
                f"Cannot resume {output_path}: saved generation provenance does not match "
                f"({target_label}, {client.spec.variant}, {p_hash})"
            )

    if existing and client.spend_guard.spent_usd == 0.0 and client.spend_guard.ledger_path is None:
        prior_spend = sum(float(rec.get("cost_usd") or 0.0) for rec in existing)
        if prior_spend > 0:
            client.spend_guard.record(prior_spend)

    # build forbidden shingle set from val/test, other rare-label files, and already-accepted passages
    forbidden: set[tuple[str, ...]] = set()
    for text in list(forbidden_val_test_texts) + list(exclude_generated_texts):
        forbidden |= word_shingles(text)
    for rec in existing:
        forbidden |= word_shingles(str(rec.get("text", "")))

    # advance RNG deterministically past already-accepted count so resume continues the sequence
    rng = random.Random(seed)
    for _ in range(len(existing)):
        rng.sample(list(train_docs_with_label), k=min(examples_per_prompt, len(train_docs_with_label)))

    max_attempts = max(count, int(count * max_attempts_factor))
    accepted = list(existing)
    attempts = 0
    progress = tqdm(total=count, initial=len(accepted), desc=f"Generating {target_label} ({client.spec.variant})")
    while len(accepted) < count and attempts < max_attempts:
        attempts += 1
        sampled = rng.sample(list(train_docs_with_label), k=min(examples_per_prompt, len(train_docs_with_label)))
        snippet_lines = "\n\n".join(
            f"Example {i + 1}: {extract_centered_snippet(doc, target_label)}" for i, doc in enumerate(sampled)
        )
        user_content = GENERATION_USER_PROMPT.format(
            target_label=target_label,
            descriptions=described,
            examples=snippet_lines,
            label_names=", ".join(labels),
        )
        messages = [
            {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        reply = client.chat(messages, schema)
        parsed = parse_generated_answer(reply.text, labels)
        if parsed is None:
            continue
        text, mentions = parsed
        if len(text.split()) < MIN_GENERATED_WORDS:
            continue
        if has_near_duplicate(text, forbidden):
            continue

        alignment = align_mentions(text, mentions)
        if alignment.unaligned:
            continue
        if not any(span["label"] == target_label for span in alignment.spans):
            continue

        record = {
            "id": f"gen-{target_label.lower()}-{len(accepted) + 1:04d}",
            "text": text,
            "spans": alignment.spans,
            "unaligned": [],
            "source": "generated",
            "target_label": target_label,
            "model": client.spec.model,
            "variant": client.spec.variant,
            "prompt_hash": p_hash,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "cache_read_tokens": reply.cache_read_tokens,
            "cost_usd": float(reply.cost_usd or 0.0),
            "seed": client.spec.seed if client.spec.accepts_seed else None,
            "temperature": client.spec.temperature if client.spec.accepts_temperature else None,
            "prompt_example_seed": seed,
            "seconds": reply.seconds,
            "parsed": True,
            "returned_mentions": len(mentions),
            "valid_label_mentions": len(mentions),
            "grounded_mentions": len(alignment.spans),
        }
        append_jsonl(output_path, record)
        forbidden |= word_shingles(text)
        accepted.append(record)
        progress.update(1)
    progress.close()

    if len(accepted) < count:
        raise RuntimeError(
            f"Incomplete generation for {target_label}: produced {len(accepted)} of {count} valid passages "
            f"in {attempts} attempts"
        )
    return accepted


# ===============================
# Scoring and annotator selection
# ===============================


def _per_label_rule_counts(
    pred_spans: Sequence[Mapping[str, Any]],
    gold_spans: Sequence[Mapping[str, Any]],
    unaligned: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Counts]]:
    """Compute strict, relaxed, and partial counts per label using the shared score_document."""
    labels = sorted(
        {str(s["label"]) for s in pred_spans}
        | {str(s["label"]) for s in gold_spans}
        | {str(m["label"]) for m in unaligned}
    )
    out: dict[str, dict[str, Counts]] = {}
    for label in labels:
        p_lbl = [s for s in pred_spans if s["label"] == label]
        g_lbl = [s for s in gold_spans if s["label"] == label]
        u_lbl = [m for m in unaligned if m["label"] == label]
        ds = score_document(p_lbl, g_lbl, unaligned=u_lbl)
        out[label] = {"strict": ds.strict, "relaxed": ds.relaxed, "partial": ds.partial}
    return out


def score_silver_vs_gold(
    silver_records: Sequence[Mapping[str, Any]],
    gold_docs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score silver records against gold on strict, relaxed, and partial F1 (micro, macro, per label)."""
    silver_by_id = {str(rec["id"]): rec for rec in silver_records}
    totals = {"strict": Counts(), "relaxed": Counts(), "partial": Counts()}
    by_label: dict[str, dict[str, Counts]] = {
        "strict": defaultdict(Counts),
        "relaxed": defaultdict(Counts),
        "partial": defaultdict(Counts),
    }

    parsed_docs = 0
    total_returned_mentions = 0
    total_valid_label_mentions = 0
    total_grounded_mentions = 0
    total_cost_usd = 0.0

    for gold in gold_docs:
        doc_id = str(gold["id"])
        silver = silver_by_id.get(doc_id)
        if silver is None:
            pred_spans: list[dict[str, Any]] = []
            unaligned: list[dict[str, Any]] = []
        else:
            total_cost_usd += float(silver.get("cost_usd") or 0.0)
            if silver.get("parsed"):
                parsed_docs += 1
            pred_spans = list(silver.get("spans") or [])
            unaligned = list(silver.get("unaligned") or [])
            returned = int(silver.get("returned_mentions", len(pred_spans) + len(unaligned)))
            valid_lbl = int(silver.get("valid_label_mentions", returned))
            grounded = int(silver.get("grounded_mentions", len(pred_spans)))
            total_returned_mentions += returned
            total_valid_label_mentions += valid_lbl
            total_grounded_mentions += grounded

        gold_spans = list(gold.get("spans") or [])
        ds = score_document(pred_spans, gold_spans, unaligned=unaligned)
        totals["strict"] += ds.strict
        totals["relaxed"] += ds.relaxed
        totals["partial"] += ds.partial

        for label, rule_map in _per_label_rule_counts(pred_spans, gold_spans, unaligned).items():
            for rule_name, counts in rule_map.items():
                by_label[rule_name][label] += counts

    n_docs = max(1, len(gold_docs))
    macro = {
        rule: (sum(c.f1 for c in label_map.values()) / len(label_map) if label_map else 0.0)
        for rule, label_map in by_label.items()
    }
    all_labels = sorted(set(by_label["strict"]) | set(by_label["relaxed"]) | set(by_label["partial"]))
    per_label_summary = {
        label: {
            "strict_precision": by_label["strict"][label].precision,
            "strict_recall": by_label["strict"][label].recall,
            "strict_f1": by_label["strict"][label].f1,
            "relaxed_f1": by_label["relaxed"][label].f1,
            "partial_f1": by_label["partial"][label].f1,
            "gold": by_label["strict"][label].gold,
            "predicted": by_label["strict"][label].predicted,
        }
        for label in all_labels
    }
    grounding_rate = total_grounded_mentions / total_returned_mentions if total_returned_mentions else 1.0
    valid_label_rate = total_valid_label_mentions / total_returned_mentions if total_returned_mentions else 1.0
    return {
        "documents": len(gold_docs),
        "strict_micro_f1": totals["strict"].f1,
        "strict_precision": totals["strict"].precision,
        "strict_recall": totals["strict"].recall,
        "strict_macro_f1": macro["strict"],
        "relaxed_micro_f1": totals["relaxed"].f1,
        "relaxed_macro_f1": macro["relaxed"],
        "partial_micro_f1": totals["partial"].f1,
        "partial_macro_f1": macro["partial"],
        "parse_rate": parsed_docs / n_docs,
        "substring_grounding_rate": grounding_rate,
        "valid_label_rate": valid_label_rate,
        "returned_mentions": total_returned_mentions,
        "grounded_mentions": total_grounded_mentions,
        "total_cost_usd": total_cost_usd,
        "cost_per_1k_docs_usd": (total_cost_usd / n_docs) * 1_000.0,
        "per_label": per_label_summary,
    }


def select_winning_annotator(
    summaries: Mapping[str, Mapping[str, Any]],
    micro_tolerance: float = 0.015,
    macro_tolerance: float = 0.030,
    min_parse_rate: float = 0.95,
    min_grounding_rate: float = 0.95,
    min_valid_label_rate: float = 0.99,
) -> str:
    """Apply Decision D2 to choose the cheapest qualifying API annotator; raise if none meets both bounds."""
    qualifying = {
        variant: stats
        for variant, stats in summaries.items()
        if stats["parse_rate"] >= min_parse_rate
        and stats["substring_grounding_rate"] >= min_grounding_rate
        and stats["valid_label_rate"] >= min_valid_label_rate
    }
    if not qualifying:
        raise RuntimeError("No screened API model passed the D2 parse, grounding, and valid-label gates")

    best_micro = max(stats["strict_micro_f1"] for stats in qualifying.values())
    best_macro = max(stats["strict_macro_f1"] for stats in qualifying.values())
    shortlist = [
        variant
        for variant, stats in qualifying.items()
        if stats["strict_micro_f1"] >= best_micro - micro_tolerance
        and stats["strict_macro_f1"] >= best_macro - macro_tolerance
    ]
    if not shortlist:
        raise RuntimeError(
            "No qualifying model satisfied both D2 accuracy bounds "
            f"(best_micro={best_micro:.4f}, best_macro={best_macro:.4f})"
        )

    return min(shortlist, key=lambda v: (qualifying[v]["cost_per_1k_docs_usd"], -qualifying[v]["strict_micro_f1"]))


def project_annotation_cost(
    docs: Sequence[Mapping[str, Any]],
    spec: ModelSpec,
    descriptions: Mapping[str, str],
    expected_output_tokens: int = 350,
) -> DryRunProjection:
    """Project API call count and USD cost for annotating docs without sending requests."""
    schema = answer_schema(list(descriptions.keys()))
    messages_batch = [
        build_messages(window.text, descriptions)
        for doc in docs
        for window in sentence_windows(str(doc["text"]), max_chars=MAX_WINDOW_CHARS)
    ]
    client = OpenRouterClient(spec, SpendGuard(cap_usd=1_000.0), api_key="dry-run-placeholder")
    return client.project_batch(messages_batch, expected_output_tokens=expected_output_tokens, schema=schema)


# ===============================
# CLI
# ===============================


def get_args() -> argparse.Namespace:
    """Parse CLI arguments for silver_pipeline.py."""
    parser = argparse.ArgumentParser(description="Two-arm silver NER annotation and rare-label generation pipeline")
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG, help="Path to models.yaml")
    parser.add_argument("--labels-config", type=Path, default=DEFAULT_LABELS_CONFIG, help="Path to ner-labels.yaml")
    parser.add_argument("--entry", type=str, default=DEFAULT_ENTRY, help="Task entry for label descriptions")
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH, help="Persistent spend ledger JSONL")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dry = subparsers.add_parser("dry-run", help="Project calls and USD spend without paid requests")
    dry.add_argument("--variant", type=str, required=True, help="Model variant name or 'all'")
    dry.add_argument("--input", type=Path, required=True, help="Input JSONL/JSONL.GZ documents")
    dry.add_argument("--expected-output-tokens", type=int, default=350, help="Expected output tokens per window")

    ann = subparsers.add_parser("annotate", help="Annotate real documents with one OpenRouter model")
    ann.add_argument("--variant", type=str, required=True, help="Model variant name")
    ann.add_argument("--input", type=Path, required=True, help="Input JSONL/JSONL.GZ documents")
    ann.add_argument("--output", type=Path, required=True, help="Output JSONL path (supports resume)")
    ann.add_argument(
        "--cap-usd", type=float, default=None, help="Per-invocation USD cap (still bounded by experiment_usd)"
    )
    ann.add_argument("--limit", type=int, default=0, help="Optional limit on number of documents (0 = all)")
    ann.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="MLflow tier tag")
    ann.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")

    gen = subparsers.add_parser("generate", help="Generate rare-label Slovene passages from train-only examples")
    gen.add_argument("--variant", type=str, required=True, help="Model variant name")
    gen.add_argument("--target-label", type=str, required=True, choices=RARE_LABELS, help="Rare label to generate")
    gen.add_argument("--count", type=int, default=300, help="Number of valid passages to generate")
    gen.add_argument("--train-input", type=Path, required=True, help="SUK train JSONL.GZ (only source of examples)")
    gen.add_argument("--val-input", type=Path, required=True, help="SUK val JSONL.GZ (for dedup guard only)")
    gen.add_argument("--test-input", type=Path, required=True, help="SUK test JSONL.GZ (for dedup guard only)")
    gen.add_argument(
        "--exclude-jsonl", type=Path, nargs="*", default=[], help="Other generated JSONL files to dedup against"
    )
    gen.add_argument("--output", type=Path, required=True, help="Output JSONL path (supports resume)")
    gen.add_argument(
        "--cap-usd", type=float, default=None, help="Per-invocation USD cap (still bounded by experiment_usd)"
    )
    gen.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="MLflow tier tag")
    gen.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")

    sc = subparsers.add_parser("score", help="Score one annotated silver JSONL against human gold")
    sc.add_argument("--silver", type=Path, required=True, help="Annotated silver JSONL")
    sc.add_argument("--gold", type=Path, required=True, help="Human gold JSONL/JSONL.GZ")

    sel = subparsers.add_parser("select", help="Score multiple validation silver files and pick the D2 winner")
    sel.add_argument("--gold", type=Path, required=True, help="SUK validation gold JSONL.GZ")
    sel.add_argument("--silver", type=str, nargs="+", required=True, help="Pairs of variant=path.jsonl")
    sel.add_argument("--output-json", type=Path, required=True, help="Path to write comparison summary and winner")

    return parser.parse_args()


def _log_api_mlflow(
    run_name: str,
    tier: str,
    variant: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact_path: Path | None = None,
) -> None:
    """Log an API annotation or generation run to MLflow with standard labflow tags."""
    ensure_experiment(MLFLOW_EXPERIMENT)
    tags = {
        "tier": tier,
        "type": "baseline",
        "variant": variant,
        "round": "R1",
        "language": "sl",
        "branch": git_branch() or "exp/silver-ner-slovenian",
        "base_commit": git_commit() or "unknown",
    }
    with mlflow_run(run_name=run_name, tags=tags):
        log_params(params)
        log_metrics(metrics)
        if artifact_path is not None and artifact_path.exists():
            log_artifact(artifact_path)


def main(args: argparse.Namespace) -> None:
    """Dispatch CLI subcommands."""
    specs, limits = load_model_specs(args.models_config)
    exp_cap = float(limits["experiment_usd"])
    descriptions = load_label_descriptions(args.labels_config, args.entry, examples="unseen")

    if args.command == "dry-run":
        docs = load_jsonl(args.input)
        variants = list(specs.keys()) if args.variant == "all" else [args.variant]
        for variant in variants:
            proj = project_annotation_cost(docs, specs[variant], descriptions, args.expected_output_tokens)
            print(
                f"{proj.variant}: calls={proj.calls} in_tok={proj.estimated_input_tokens} "
                f"out_tok={proj.estimated_output_tokens} est_usd=${proj.estimated_usd:.2f}"
            )
        return

    if args.command == "annotate":
        docs = load_jsonl(args.input)
        if args.limit > 0:
            docs = docs[: args.limit]
        run_cap = float(args.cap_usd) if args.cap_usd is not None else float(limits.get("val_screen_usd", exp_cap))
        guard = SpendGuard(cap_usd=run_cap, experiment_cap_usd=exp_cap, ledger_path=args.ledger_path)
        client = OpenRouterClient(specs[args.variant], guard)
        records = annotate_documents(docs, client, descriptions, args.output)
        if not args.no_mlflow:
            _log_api_mlflow(
                run_name=f"annotate-{args.variant}",
                tier=args.tier,
                variant=args.variant,
                params={
                    "model": specs[args.variant].model,
                    "input_file": str(args.input),
                    "input_sha256": file_sha256(args.input),
                    "documents": len(docs),
                },
                metrics={
                    "parsed_docs": float(sum(1 for r in records if r.get("parsed"))),
                    "run_spent_usd": guard.spent_usd,
                    "experiment_spent_usd": guard.experiment_spent_usd,
                },
                artifact_path=args.output,
            )
        logger.info(
            "finished annotation variant=%s run_usd=%.4f exp_usd=%.4f",
            args.variant,
            guard.spent_usd,
            guard.experiment_spent_usd,
        )
        return

    if args.command == "generate":
        train_docs = [
            doc
            for doc in load_jsonl(args.train_input)
            if any(span["label"] == args.target_label for span in doc.get("spans") or [])
        ]
        forbidden_texts = [str(doc["text"]) for doc in load_jsonl(args.val_input) + load_jsonl(args.test_input)]
        exclude_texts = [str(rec["text"]) for p in args.exclude_jsonl if p.exists() for rec in load_jsonl(p)]
        run_cap = float(args.cap_usd) if args.cap_usd is not None else exp_cap
        guard = SpendGuard(cap_usd=run_cap, experiment_cap_usd=exp_cap, ledger_path=args.ledger_path)
        client = OpenRouterClient(specs[args.variant], guard)
        records = generate_rare_passages(
            target_label=args.target_label,
            count=args.count,
            train_docs_with_label=train_docs,
            forbidden_val_test_texts=forbidden_texts,
            client=client,
            descriptions=descriptions,
            output_path=args.output,
            exclude_generated_texts=exclude_texts,
        )
        if not args.no_mlflow:
            _log_api_mlflow(
                run_name=f"generate-{args.target_label.lower()}-{args.variant}",
                tier=args.tier,
                variant=args.variant,
                params={
                    "model": specs[args.variant].model,
                    "target_label": args.target_label,
                    "count": args.count,
                    "train_sha256": file_sha256(args.train_input),
                },
                metrics={
                    "accepted_passages": float(len(records)),
                    "run_spent_usd": guard.spent_usd,
                    "experiment_spent_usd": guard.experiment_spent_usd,
                },
                artifact_path=args.output,
            )
        logger.info(
            "finished generation label=%s run_usd=%.4f exp_usd=%.4f",
            args.target_label,
            guard.spent_usd,
            guard.experiment_spent_usd,
        )
        return

    if args.command == "score":
        summary = score_silver_vs_gold(load_jsonl(args.silver), load_jsonl(args.gold))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.command == "select":
        gold = load_jsonl(args.gold)
        summaries: dict[str, dict[str, Any]] = {}
        for spec_arg in args.silver:
            variant, raw_path = spec_arg.split("=", 1)
            summaries[variant] = score_silver_vs_gold(load_jsonl(Path(raw_path)), gold)
        winner = select_winning_annotator(summaries)
        report = {"winner": winner, "summaries": summaries}
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"winner": winner, "cost_per_1k_usd": summaries[winner]["cost_per_1k_docs_usd"]}, indent=2))


if __name__ == "__main__":
    main(get_args())
