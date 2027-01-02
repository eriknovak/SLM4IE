"""Two-arm silver NER pipeline: annotate real Slovene documents and generate rare-label passages.

Subcommands:
    dry-run     Project API calls, tokens, and USD spend without sending requests.
    annotate    Annotate a JSONL/JSONL.GZ document split with one OpenRouter model.
    generate    Generate synthetic Slovene passages for rare SUK labels using train-only examples.
    score       Score annotated silver records against human gold and compute quality gates.

Args:
    --models-config: Path to configs/models.yaml.
    --labels-config: Path to configs/evaluation/ner-labels.yaml.
    --variant: Model variant name declared in configs/models.yaml.
    --input: Path to input JSONL or JSONL.GZ documents.
    --output: Path to output JSONL file (supports safe resume).
    --cap-usd: Hard USD spend cap for this invocation.

Example:
    uv run --group evaluation python silver_pipeline.py dry-run --variant claude-haiku-5-5 --input data/tasks/ner/suk/val.jsonl.gz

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
    answer_schema,
    build_messages,
    load_label_descriptions,
    parse_answer,
    sentence_windows,
)
from slm4ie.evaluation.scoring import Counts, DocumentScore, align_mentions, macro_f1, score_document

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
DEFAULT_ENTRY = "ner/suk"
RARE_LABELS = ("MISC", "DERIV-PER")
MIN_GENERATED_WORDS = 40
DEDUP_SHINGLE_WORDS = 12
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
# IO and schema helpers
# ===============================


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL or JSONL.GZ records from disk.

    Args:
        path: Path to a .jsonl or .jsonl.gz file.

    Returns:
        List of parsed JSON dictionaries.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSON record to a JSONL file, creating parent folders if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def prompt_hash(descriptions: Mapping[str, str], template: str) -> str:
    """Compute a stable 12-character SHA-256 hash of prompt template and label descriptions."""
    blob = json.dumps({"template": template, "descriptions": dict(descriptions)}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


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
        if not isinstance(mention_text, str) or not mention_text or label not in allowed:
            return None
        mentions.append({"text": mention_text, "label": str(label)})
    return text.strip(), mentions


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
    """Annotate real Slovene documents in sentence windows with safe resume and provenance.

    Documents whose response fails schema parsing after bounded retries are recorded with
    `parsed=False` so downstream training can exclude them rather than injecting empty labels.

    Args:
        docs: Input documents, each carrying `id` and `text`.
        client: Configured OpenRouterClient with SpendGuard.
        descriptions: Label name to description mapping.
        output_path: JSONL file where completed records are appended incrementally.
        max_window_chars: Maximum sentence-window length in characters.
        max_parse_retries: Extra attempts when a window answer fails schema parsing.

    Returns:
        All completed records (previously saved plus newly annotated).
    """
    # resume from existing output file and credit its prior spend
    existing: list[dict[str, Any]] = load_jsonl(output_path) if output_path.exists() else []
    done_ids = {str(rec["id"]) for rec in existing}
    if existing and client.spend_guard.spent_usd == 0.0:
        prior_spend = sum(float(rec.get("cost_usd") or 0.0) for rec in existing)
        if prior_spend > 0:
            client.spend_guard.record(prior_spend)

    labels = list(descriptions.keys())
    schema = answer_schema(labels)
    p_hash = prompt_hash(descriptions, "slm4ie.evaluation.prompts.USER_PROMPT")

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
        cost_usd = seconds = 0.0
        all_parsed = True

        for window in windows:
            messages = build_messages(window.text, descriptions)
            parsed_mentions = None
            for _ in range(max_parse_retries + 1):
                reply = client.chat(messages, schema)
                input_tokens += reply.input_tokens
                output_tokens += reply.output_tokens
                cache_read_tokens += reply.cache_read_tokens
                cost_usd += float(reply.cost_usd or 0.0)
                seconds += reply.seconds
                parsed_mentions = parse_answer(reply.text, labels)
                if parsed_mentions is not None:
                    break

            if parsed_mentions is None:
                all_parsed = False
                continue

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
            "seed": client.spec.seed,
            "seconds": seconds,
            "parsed": all_parsed,
            "valid_labels_ok": all_parsed and all(s["label"] in descriptions for s in spans),
            "substring_grounded_ok": all_parsed and len(unaligned) == 0,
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
    seed: int = 13,
    examples_per_prompt: int = 3,
    max_attempts_factor: float = 1.5,
) -> list[dict[str, Any]]:
    """Generate synthetic Slovene passages containing target_label and annotated for all five labels.

    Few-shot style examples are sampled strictly from train_docs_with_label (never validation or test),
    and every accepted passage is checked for schema validity, exact span alignment, minimum length,
    presence of target_label, and absence of near-duplicate overlap with validation or test texts.

    Args:
        target_label: Rare label to target (`MISC` or `DERIV-PER`).
        count: Number of valid passages to generate.
        train_docs_with_label: Native SUK training documents carrying target_label.
        forbidden_val_test_texts: Validation and test texts checked for near-duplicate overlap.
        client: Configured OpenRouterClient with SpendGuard.
        descriptions: Full five-label descriptions mapping.
        output_path: JSONL file where accepted passages are appended incrementally.
        seed: Random seed for sampling few-shot training examples.
        examples_per_prompt: Number of native training snippets shown per prompt.
        max_attempts_factor: Multiplier bounding total API attempts relative to count.

    Returns:
        List of accepted generated records (previously saved plus newly generated).
    """
    if target_label not in descriptions:
        raise ValueError(f"Unknown target_label '{target_label}'; expected one of {list(descriptions)}")
    if not train_docs_with_label:
        raise ValueError(f"No training documents provided for target_label '{target_label}'")

    existing = load_jsonl(output_path) if output_path.exists() else []
    if existing and client.spend_guard.spent_usd == 0.0:
        prior_spend = sum(float(rec.get("cost_usd") or 0.0) for rec in existing)
        if prior_spend > 0:
            client.spend_guard.record(prior_spend)

    # build forbidden shingle set from validation/test plus already-generated passages
    forbidden: set[tuple[str, ...]] = set()
    for text in forbidden_val_test_texts:
        forbidden |= word_shingles(text)
    for rec in existing:
        forbidden |= word_shingles(str(rec.get("text", "")))

    labels = list(descriptions.keys())
    described = "\n".join(f"- {label}: {desc}" for label, desc in descriptions.items())
    schema = generation_schema(labels)
    p_hash = prompt_hash(descriptions, GENERATION_USER_PROMPT)
    rng = random.Random(seed)
    max_attempts = max(count, int(count * max_attempts_factor))

    accepted = list(existing)
    attempts = 0
    progress = tqdm(total=count, initial=len(accepted), desc=f"Generating {target_label} ({client.spec.variant})")
    while len(accepted) < count and attempts < max_attempts:
        attempts += 1
        sampled = rng.sample(list(train_docs_with_label), k=min(examples_per_prompt, len(train_docs_with_label)))
        snippet_lines = "\n\n".join(f"Example {i + 1}: {str(doc['text'])[:500]}" for i, doc in enumerate(sampled))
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
            "seed": seed + attempts,
            "seconds": reply.seconds,
            "parsed": True,
            "valid_labels_ok": True,
            "substring_grounded_ok": True,
        }
        append_jsonl(output_path, record)
        forbidden |= word_shingles(text)
        accepted.append(record)
        progress.update(1)
    progress.close()
    return accepted


# ===============================
# Scoring and annotator selection
# ===============================


def score_silver_vs_gold(
    silver_records: Sequence[Mapping[str, Any]],
    gold_docs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score silver annotation records against human gold documents on all span rules and gates.

    Args:
        silver_records: Records emitted by `annotate_documents`.
        gold_docs: Human gold documents carrying `id` and `spans`.

    Returns:
        Dictionary with micro/macro strict, relaxed, and partial F1, per-label counts,
        parse/grounding/valid-label rates, and cost per 1,000 documents.
    """
    silver_by_id = {str(rec["id"]): rec for rec in silver_records}
    doc_scores: list[DocumentScore] = []
    strict_total = Counts()
    relaxed_total = Counts()
    partial_total = Counts()
    by_label: dict[str, Counts] = defaultdict(Counts)

    parsed_count = grounded_count = valid_labels_count = 0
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
                parsed_count += 1
            if silver.get("substring_grounded_ok"):
                grounded_count += 1
            if silver.get("valid_labels_ok"):
                valid_labels_count += 1
            pred_spans = list(silver.get("spans") or [])
            unaligned = list(silver.get("unaligned") or [])

        score = score_document(pred_spans, gold.get("spans") or [], unaligned=unaligned)
        doc_scores.append(score)
        strict_total += score.strict
        relaxed_total += score.relaxed
        partial_total += score.partial
        for label, counts in score.by_label.items():
            by_label[label] += counts

    n_docs = max(1, len(gold_docs))
    per_label_summary = {
        label: {
            "precision": counts.precision,
            "recall": counts.recall,
            "f1": counts.f1,
            "gold": counts.gold,
            "predicted": counts.predicted,
        }
        for label, counts in sorted(by_label.items())
    }
    return {
        "documents": len(gold_docs),
        "strict_micro_f1": strict_total.f1,
        "strict_precision": strict_total.precision,
        "strict_recall": strict_total.recall,
        "strict_macro_f1": macro_f1(doc_scores),
        "relaxed_micro_f1": relaxed_total.f1,
        "partial_micro_f1": partial_total.f1,
        "parse_rate": parsed_count / n_docs,
        "substring_grounding_rate": grounded_count / n_docs,
        "valid_label_rate": valid_labels_count / n_docs,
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
    """Apply Decision D2 to choose the cheapest qualifying API annotator.

    Args:
        summaries: Mapping from variant name to output of `score_silver_vs_gold`.
        micro_tolerance: Maximum drop below the top strict micro F1 (default 1.5 points).
        macro_tolerance: Maximum drop below the top five-label macro F1 (default 3.0 points).
        min_parse_rate: Minimum schema parse rate (default 0.95).
        min_grounding_rate: Minimum substring grounding rate (default 0.95).
        min_valid_label_rate: Minimum valid label rate (default 0.99).

    Returns:
        Variant name of the selected annotator.

    Raises:
        RuntimeError: If no model passes the quality gates.
    """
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
        shortlist = [max(qualifying, key=lambda v: qualifying[v]["strict_micro_f1"])]

    return min(shortlist, key=lambda v: (qualifying[v]["cost_per_1k_docs_usd"], -qualifying[v]["strict_micro_f1"]))


def project_annotation_cost(
    docs: Sequence[Mapping[str, Any]],
    spec: ModelSpec,
    descriptions: Mapping[str, str],
    expected_output_tokens: int = 350,
) -> DryRunProjection:
    """Project API call count and USD cost for annotating docs without sending requests."""
    messages_batch = [
        build_messages(window.text, descriptions)
        for doc in docs
        for window in sentence_windows(str(doc["text"]), max_chars=MAX_WINDOW_CHARS)
    ]
    client = OpenRouterClient(spec, SpendGuard(cap_usd=1_000.0), api_key="dry-run-placeholder")
    return client.project_batch(messages_batch, expected_output_tokens=expected_output_tokens)


# ===============================
# CLI
# ===============================


def get_args() -> argparse.Namespace:
    """Parse CLI arguments for silver_pipeline.py."""
    parser = argparse.ArgumentParser(description="Two-arm silver NER annotation and rare-label generation pipeline")
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG, help="Path to models.yaml")
    parser.add_argument("--labels-config", type=Path, default=DEFAULT_LABELS_CONFIG, help="Path to ner-labels.yaml")
    parser.add_argument("--entry", type=str, default=DEFAULT_ENTRY, help="Task entry for label descriptions")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dry = subparsers.add_parser("dry-run", help="Project calls and USD spend without paid requests")
    dry.add_argument("--variant", type=str, required=True, help="Model variant name or 'all'")
    dry.add_argument("--input", type=Path, required=True, help="Input JSONL/JSONL.GZ documents")
    dry.add_argument("--expected-output-tokens", type=int, default=350, help="Expected output tokens per window")

    ann = subparsers.add_parser("annotate", help="Annotate real documents with one OpenRouter model")
    ann.add_argument("--variant", type=str, required=True, help="Model variant name")
    ann.add_argument("--input", type=Path, required=True, help="Input JSONL/JSONL.GZ documents")
    ann.add_argument("--output", type=Path, required=True, help="Output JSONL path (supports resume)")
    ann.add_argument("--cap-usd", type=float, default=15.0, help="Hard USD spend cap for this run")
    ann.add_argument("--limit", type=int, default=0, help="Optional limit on number of documents (0 = all)")

    gen = subparsers.add_parser("generate", help="Generate rare-label Slovene passages from train-only examples")
    gen.add_argument("--variant", type=str, required=True, help="Model variant name")
    gen.add_argument("--target-label", type=str, required=True, choices=RARE_LABELS, help="Rare label to generate")
    gen.add_argument("--count", type=int, default=300, help="Number of valid passages to generate")
    gen.add_argument("--train-input", type=Path, required=True, help="SUK train JSONL.GZ (only source of examples)")
    gen.add_argument("--val-input", type=Path, required=True, help="SUK val JSONL.GZ (for dedup guard only)")
    gen.add_argument("--test-input", type=Path, required=True, help="SUK test JSONL.GZ (for dedup guard only)")
    gen.add_argument("--output", type=Path, required=True, help="Output JSONL path (supports resume)")
    gen.add_argument("--cap-usd", type=float, default=10.0, help="Hard USD spend cap for this run")

    sc = subparsers.add_parser("score", help="Score annotated silver records against human gold")
    sc.add_argument("--silver", type=Path, required=True, help="Annotated silver JSONL")
    sc.add_argument("--gold", type=Path, required=True, help="Human gold JSONL/JSONL.GZ")

    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Dispatch CLI subcommands."""
    specs, _ = load_model_specs(args.models_config)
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
        client = OpenRouterClient(specs[args.variant], SpendGuard(cap_usd=args.cap_usd))
        annotate_documents(docs, client, descriptions, args.output)
        logger.info("finished annotation variant=%s spent_usd=%.4f", args.variant, client.spend_guard.spent_usd)
        return

    if args.command == "generate":
        train_docs = [
            doc
            for doc in load_jsonl(args.train_input)
            if any(span["label"] == args.target_label for span in doc.get("spans") or [])
        ]
        forbidden_texts = [str(doc["text"]) for doc in load_jsonl(args.val_input) + load_jsonl(args.test_input)]
        client = OpenRouterClient(specs[args.variant], SpendGuard(cap_usd=args.cap_usd))
        generate_rare_passages(
            target_label=args.target_label,
            count=args.count,
            train_docs_with_label=train_docs,
            forbidden_val_test_texts=forbidden_texts,
            client=client,
            descriptions=descriptions,
            output_path=args.output,
        )
        logger.info("finished generation label=%s spent_usd=%.4f", args.target_label, client.spend_guard.spent_usd)
        return

    if args.command == "score":
        summary = score_silver_vs_gold(load_jsonl(args.silver), load_jsonl(args.gold))
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(get_args())
