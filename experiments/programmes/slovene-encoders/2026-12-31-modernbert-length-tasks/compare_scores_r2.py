"""Compare Round 2 rate-tuned runs with macro metrics, independent-seed resampling and split-seed control.

Args:
    --results: Folder of task/variant/seed directories with counts.csv and run_id.txt.
    --output: Destination for the Round 2 comparison tables.
    --validation-only: Ignore test rows and select durations on validation alone.
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/compare_scores_r2.py --results round-two --output tables --validation-only
"""

import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
import yaml

from compare_scores import BOOTSTRAP_SEED, DEFAULT_DRAWS, PRIMARY, verify_identity

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from table_rules import save_table  # noqa: E402

# ===============================
# Constants
# ===============================

HERE = Path(__file__).resolve().parent
CONFIG_R2 = yaml.safe_load((HERE / "configs/ablation-duration-r2.yaml").read_text())
TOKENS_R2 = {
    "pilot-length-tuned": 66_838_751_852,
    "four-pass-tuned": 113_481_152_741,
    "six-pass-tuned": 170_219_472_619,
}
VARIANTS_R2 = tuple(TOKENS_R2)
CONTROL_VARIANT = CONFIG_R2["control"]["variant"]
CONTROL_PARENT = CONFIG_R2["control"]["parent"]
SEEDS_R2 = tuple(CONFIG_R2["seeds"])
CONTROL_SEEDS = tuple(CONFIG_R2["control_seeds"])
CORE_NER_LABELS = ("PER", "LOC", "ORG")
SUPPORTED_TAG_MIN_DOCS = int(CONFIG_R2["supported_tag_min_docs"])


# ===============================
# Helpers
# ===============================


def _registry_labels():
    registry = yaml.safe_load((HERE.parents[3] / "configs/data/tasks.yaml").read_text())["entries"]
    return list(registry["ner/suk"]["labels"]), list(registry["pos/ssj_ud"]["labels"])


def _expected_cells(task: str, validation_only: bool):
    ner_labels, pos_tags = _registry_labels()
    if task == "ner":
        splits = [("val", "suk")]
        if not validation_only:
            splits.extend([("test", "suk"), ("test", "janes_tag")])
        metrics = [
            "strict_f1",
            "relaxed_f1",
            "partial_f1",
            *(f"label_{label}" for label in ner_labels),
            *(f"recall_{label}" for label in ner_labels),
        ]
    elif task == "pos":
        splits = [("val", "ssj_ud")] if validation_only else [("val", "ssj_ud"), ("test", "ssj_ud")]
        metrics = ["accuracy", *(f"accuracy_{tag}" for tag in pos_tags), *(f"tag_f1_{tag}" for tag in pos_tags)]
    else:
        splits = [("val", "ssj_ud")] if validation_only else [("val", "ssj_ud"), ("test", "ssj_ud")]
        metrics = ["las", "uas"]
    return {(split, dataset, metric) for split, dataset in splits for metric in metrics}


def _read_run(folder: Path, validation_only: bool, expected, groups):
    counts = defaultdict(dict)
    with (folder / "counts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if validation_only and row["split"] == "test":
                continue
            key = row["split"], row["dataset"], row["metric"]
            document = row["document"]
            numerator, denominator = int(row["numerator"]), int(row["denominator"])
            if not document or document in counts[key] or not 0 <= numerator <= denominator:
                raise ValueError(f"{folder}: invalid or repeated counts for {key} document {document!r}")
            counts[key][document] = numerator, denominator

    if counts.keys() != expected:
        raise ValueError(f"{folder}: missing or unexpected metric cells: {counts.keys() ^ expected}")
    for (split, dataset, metric), rows in counts.items():
        ids = groups.setdefault((split, dataset), set(rows))
        if rows.keys() != ids:
            raise ValueError(f"{folder}: unpaired documents on {split} {dataset} {metric}")
    return counts


def _draw_document_weights(size: int, draws: int):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.multinomial(size, np.full(size, 1 / size), size=draws).astype(float)


def _draw_independent_seeds(n_draws: int, n_variants: int, n_seeds: int):
    rng = np.random.default_rng([BOOTSTRAP_SEED, 2])
    return rng.integers(n_seeds, size=(n_draws, n_variants, n_seeds))


def _resample_ratio(counts: np.ndarray, draws: int):
    """Resample documents (shared) and seeds (independent across variants) for one ratio metric."""
    size, n_variants, n_seeds, _ = counts.shape
    weights = _draw_document_weights(size, draws)
    totals = (weights @ counts.reshape(size, -1)).reshape(draws, n_variants, n_seeds, 2)
    valid = (totals[..., 1] > 0).all(axis=(1, 2))
    totals = totals[valid]
    scores = 100.0 * totals[..., 0] / totals[..., 1]
    seeds = _draw_independent_seeds(len(scores), n_variants, n_seeds)
    independent = np.take_along_axis(scores, seeds, axis=2).mean(axis=2)
    return scores.mean(axis=2), independent


def _resample_macro(component_counts: list[np.ndarray], draws: int):
    """Resample documents and independent seeds for an unweighted macro average of ratio metrics."""
    size, n_variants, n_seeds, _ = component_counts[0].shape
    weights = _draw_document_weights(size, draws)
    per_class = []
    valid = np.ones(draws, dtype=bool)
    for counts in component_counts:
        totals = (weights @ counts.reshape(size, -1)).reshape(draws, n_variants, n_seeds, 2)
        valid &= (totals[..., 1] > 0).all(axis=(1, 2))
        per_class.append(totals)
    if not valid.any():
        return np.empty((0, n_variants)), np.empty((0, n_variants))
    stacked = np.stack([100.0 * t[valid, ..., 0] / t[valid, ..., 1] for t in per_class], axis=0)
    macro_scores = stacked.mean(axis=0)
    seeds = _draw_independent_seeds(len(macro_scores), n_variants, n_seeds)
    independent = np.take_along_axis(macro_scores, seeds, axis=2).mean(axis=2)
    return macro_scores.mean(axis=2), independent


def _interval(samples: np.ndarray, name: str, alpha: float = 0.05):
    if not len(samples):
        return {f"{name}_low": None, f"{name}_high": None, f"{name}_se": None}
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    error = samples.std(ddof=1) if len(samples) > 1 else None
    return {
        f"{name}_low": float(low),
        f"{name}_high": float(high),
        f"{name}_se": float(error) if error is not None else None,
    }


def _two_sided_p(samples: np.ndarray):
    if not len(samples):
        return None
    pos = (1 + int((samples >= 0).sum())) / (1 + len(samples))
    neg = (1 + int((samples <= 0).sum())) / (1 + len(samples))
    return min(1.0, 2.0 * min(pos, neg))


def _summary(values: np.ndarray, documents: np.ndarray, independent: np.ndarray):
    return {
        **_interval(documents, "document"),
        **_interval(independent, "independent"),
        "valid_draws": len(documents),
        "seed_sd": float(values.std(ddof=1)),
        "seed_min": float(values.min()),
        "seed_max": float(values.max()),
    }


def _pooled_scores(counts: np.ndarray):
    totals = counts.sum(axis=0)
    if (totals[..., 1] == 0).any():
        return None
    return 100.0 * totals[..., 0] / totals[..., 1]


def _record_metric(tables, key, scores, documents, independent, variants, run_ids, seeds):
    if key["metric"] == PRIMARY[key["task"]]:
        for method, samples in (("document", documents), ("independent", independent)):
            winners = samples == samples.max(axis=1, keepdims=True)
            shares = (winners / winners.sum(axis=1, keepdims=True)).mean(axis=0)
            for variant, share in zip(variants, shares, strict=True):
                tables["r2-rank-frequency-by-duration"].append(
                    dict(**key, resampling=method, variant=variant, first_place_share=float(share))
                )
    for i, variant in enumerate(variants):
        row = {**key, "variant": variant, "pretraining_tokens": TOKENS_R2[variant]}
        for j, seed in enumerate(seeds):
            tables["r2-score-by-run"].append(
                {**row, "seed": seed, "score_points": float(scores[i, j]), "run_id": run_ids[variant, seed]}
            )
        tables["r2-score-by-duration"].append(
            {**row, "score_points": float(scores[i].mean()), **_summary(scores[i], documents[:, i], independent[:, i])}
        )

    for i, j in combinations(range(len(variants)), 2):
        # seed numbering across checkpoints conveys no pairing
        seed_se = np.sqrt((scores[j].var(ddof=1) + scores[i].var(ddof=1)) / len(seeds))
        diff_doc = documents[:, j] - documents[:, i]
        diff_ind = independent[:, j] - independent[:, i]
        row = {
            **key,
            "variant": variants[j],
            "reference": variants[i],
            "difference_points": float(scores[j].mean() - scores[i].mean()),
            **_interval(diff_doc, "document"),
            **_interval(diff_ind, "independent"),
            "valid_draws": len(diff_ind),
            "independent_seed_se": float(seed_se),
            "seed_ranges_disjoint": bool(scores[j].min() > scores[i].max() or scores[i].min() > scores[j].max()),
            "p_document": _two_sided_p(diff_doc),
            "p_independent": _two_sided_p(diff_ind),
            "bonferroni_low": None,
            "bonferroni_high": None,
            "holm_p_independent": None,
        }
        tables["r2-difference-by-duration"].append(row)

    if key["split"] == "val" and key["metric"] == PRIMARY[key["task"]]:
        for method, samples in (("document", documents), ("independent", independent)):
            _retain(tables, key, scores.mean(axis=1), method, samples, variants)


def _retain(tables, key, means, method, samples, variants):
    if len(samples) < 2:
        raise ValueError(f"Too few finite bootstrap draws for {key}")
    best = int(means.argmax())
    diffs = samples[:, [best]] - samples
    errors = diffs.std(axis=0, ddof=1)
    # self-comparison is identically zero, never two independent draws of best
    errors[best] = 0.0
    for i, variant in enumerate(variants):
        gap = float(means[best] - means[i])
        tables["r2-retention-by-duration"].append(
            {
                **key,
                "resampling": method,
                "variant": variant,
                "best": variants[best],
                "score_points": float(means[i]),
                "gap_points": gap,
                "paired_se": float(errors[i]),
                "retained": bool(gap <= errors[i]),
            }
        )


def _recommend(tables):
    for method in ("document", "independent"):
        retained = {task: [] for task in PRIMARY}
        for row in tables["r2-retention-by-duration"]:
            if row["resampling"] == method and row["retained"]:
                retained[row["task"]].append(row["variant"])
        common = next((v for v in VARIANTS_R2 if all(v in choices for choices in retained.values())), None)
        for task, choices in retained.items():
            tables["r2-recommendation-by-task"].append(
                {
                    "task": task,
                    "metric": PRIMARY[task],
                    "resampling": method,
                    "task_choice": choices[0],
                    "task_tokens": TOKENS_R2[choices[0]],
                    "common_choice": common,
                    "common_tokens": TOKENS_R2.get(common),
                }
            )


def _apply_primary_multiplicity(tables, primary_samples):
    """Apply Holm-Bonferroni step-down adjustment across the 12 primary test pairs."""
    primary_rows = [
        (idx, row)
        for idx, row in enumerate(tables["r2-difference-by-duration"])
        if row["split"] == "test" and row["metric"] == PRIMARY[row["task"]]
    ]
    m = len(primary_rows)
    if not m:
        return
    alpha_bonf = 0.05 / m
    for _, row in primary_rows:
        sample_key = (row["task"], row["split"], row["dataset"], row["metric"], row["variant"], row["reference"])
        samples = primary_samples[sample_key]
        if len(samples):
            low, high = np.quantile(samples, [alpha_bonf / 2, 1 - alpha_bonf / 2])
            row["bonferroni_low"] = float(low)
            row["bonferroni_high"] = float(high)

    ordered = sorted(
        primary_rows, key=lambda item: item[1]["p_independent"] if item[1]["p_independent"] is not None else 1.0
    )
    running_max = 0.0
    for rank, (_, row) in enumerate(ordered):
        raw_p = row["p_independent"] if row["p_independent"] is not None else 1.0
        adjusted = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, adjusted)
        row["holm_p_independent"] = running_max


def _agreement(tables):
    """Compare validation top-1 and retained choice against in-domain test top-1 (excluding Janes-Tag transfer)."""
    in_domain = {"ner": "suk", "pos": "ssj_ud", "parse": "ssj_ud"}
    for task, dataset in in_domain.items():
        metric = PRIMARY[task]
        val_rows = [
            r
            for r in tables["r2-score-by-duration"]
            if r["task"] == task and r["split"] == "val" and r["dataset"] == dataset and r["metric"] == metric
        ]
        test_rows = [
            r
            for r in tables["r2-score-by-duration"]
            if r["task"] == task and r["split"] == "test" and r["dataset"] == dataset and r["metric"] == metric
        ]
        if not val_rows or not test_rows:
            continue
        val_top = max(val_rows, key=lambda r: r["score_points"])["variant"]
        test_top = max(test_rows, key=lambda r: r["score_points"])["variant"]
        for method in ("document", "independent"):
            rec = next(
                r for r in tables["r2-recommendation-by-task"] if r["task"] == task and r["resampling"] == method
            )
            tables["r2-validation-test-agreement-by-task"].append(
                dict(
                    task=task,
                    dataset=dataset,
                    metric=metric,
                    resampling=method,
                    val_top1=val_top,
                    val_choice=rec["task_choice"],
                    test_top1=test_top,
                    top1_agrees=bool(val_top == test_top),
                    choice_matches_test_top1=bool(rec["task_choice"] == test_top),
                )
            )


def _compare_control(tables, task, split, dataset, metric, documents, parent_counts, control_counts, draws):
    """Compare four-pass-control (seeds 6-10) against four-pass-tuned (seeds 1-5)."""
    pair = np.concatenate([parent_counts, control_counts], axis=1)
    scores = _pooled_scores(pair)
    if scores is None:
        return
    doc_s, ind_s = _resample_ratio(pair, draws)
    diff_doc = doc_s[:, 1] - doc_s[:, 0]
    diff_ind = ind_s[:, 1] - ind_s[:, 0]
    ind_ci = _interval(diff_ind, "independent")
    tables["r2-control-by-task"].append(
        dict(
            task=task,
            split=split,
            dataset=dataset,
            metric=metric,
            documents=len(documents),
            parent_score=float(scores[0].mean()),
            control_score=float(scores[1].mean()),
            difference_points=float(scores[1].mean() - scores[0].mean()),
            **_interval(diff_doc, "document"),
            **ind_ci,
            valid_draws=len(doc_s),
            ci_includes_zero=bool(ind_ci["independent_low"] <= 0.0 <= ind_ci["independent_high"])
            if ind_ci["independent_low"] is not None
            else None,
        )
    )


def _compare_control_macro(tables, task, split, dataset, metric, documents, parent_list, control_list, draws):
    pairs = [np.concatenate([p, c], axis=1) for p, c in zip(parent_list, control_list, strict=True)]
    comp_scores = [_pooled_scores(pair) for pair in pairs]
    if any(s is None for s in comp_scores):
        return
    scores = np.stack(comp_scores, axis=0).mean(axis=0)
    doc_s, ind_s = _resample_macro(pairs, draws)
    diff_doc = doc_s[:, 1] - doc_s[:, 0]
    diff_ind = ind_s[:, 1] - ind_s[:, 0]
    ind_ci = _interval(diff_ind, "independent")
    tables["r2-control-by-task"].append(
        dict(
            task=task,
            split=split,
            dataset=dataset,
            metric=metric,
            documents=len(documents),
            parent_score=float(scores[0].mean()),
            control_score=float(scores[1].mean()),
            difference_points=float(scores[1].mean() - scores[0].mean()),
            **_interval(diff_doc, "document"),
            **ind_ci,
            valid_draws=len(doc_s),
            ci_includes_zero=bool(ind_ci["independent_low"] <= 0.0 <= ind_ci["independent_high"])
            if ind_ci["independent_low"] is not None
            else None,
        )
    )


# ===============================
# Main Function
# ===============================


def compare_r2(results: Path, output: Path, draws: int = DEFAULT_DRAWS, *, validation_only: bool = False) -> None:
    """Write all Round 2 comparison tables, keeping four-pass-control isolated from duration selection."""
    if draws < 2:
        raise ValueError(f"At least two bootstrap replicates required, got {draws}")

    ner_labels, pos_tags = _registry_labels()
    tables, groups, seen = defaultdict(list), {}, set()
    primary_samples = {}

    for task in PRIMARY:
        expected = _expected_cells(task, validation_only)
        folders = {(v, s): results / task / v / str(s) for v, s in product(VARIANTS_R2, SEEDS_R2)}
        runs = {run: _read_run(folder, validation_only, expected, groups) for run, folder in folders.items()}
        run_ids = {run: (folder / "run_id.txt").read_text().strip() for run, folder in folders.items()}
        for (variant, seed), folder in folders.items():
            verify_identity(folder, task, variant, seed)
            run_id = run_ids[variant, seed]
            if not run_id or run_id in seen:
                raise ValueError(f"{folder}: missing or repeated run ID {run_id!r}")
            seen.add(run_id)

        # require all control fits, but keep them outside duration retention
        control_folders = {s: results / task / CONTROL_VARIANT / str(s) for s in CONTROL_SEEDS}
        has_control = all((f / "counts.csv").is_file() for f in control_folders.values())
        if not has_control:
            raise ValueError(f"Missing control counts for {task}")
        control_runs = None
        if has_control:
            control_runs = {s: _read_run(f, validation_only, expected, groups) for s, f in control_folders.items()}
            for seed, folder in control_folders.items():
                verify_identity(folder, task, CONTROL_VARIANT, seed)
                rid = (folder / "run_id.txt").read_text().strip()
                if not rid or rid in seen:
                    raise ValueError(f"{folder}: missing or repeated control run ID {rid!r}")
                seen.add(rid)

        splits = sorted({(split, dataset) for split, dataset, _ in expected})
        for split, dataset in splits:
            first_metric = next(m for sp, ds, m in expected if (sp, ds) == (split, dataset))
            documents = sorted(next(iter(runs.values()))[split, dataset, first_metric])

            def pack_counts(metric_name):
                raw = [
                    [runs[v, s][split, dataset, metric_name][doc] for v, s in product(VARIANTS_R2, SEEDS_R2)]
                    for doc in documents
                ]
                return np.asarray(raw, dtype=float).reshape(len(documents), len(VARIANTS_R2), len(SEEDS_R2), 2)

            def pack_control(metric_name):
                parent_raw = [
                    [runs[CONTROL_PARENT, s][split, dataset, metric_name][doc] for s in SEEDS_R2] for doc in documents
                ]
                ctrl_raw = [
                    [control_runs[s][split, dataset, metric_name][doc] for s in CONTROL_SEEDS] for doc in documents
                ]
                return (
                    np.asarray(parent_raw, dtype=float).reshape(len(documents), 1, len(SEEDS_R2), 2),
                    np.asarray(ctrl_raw, dtype=float).reshape(len(documents), 1, len(CONTROL_SEEDS), 2),
                )

            cell_metrics = sorted(m for sp, ds, m in expected if (sp, ds) == (split, dataset))
            for metric_name in cell_metrics:
                counts = pack_counts(metric_name)
                scores = _pooled_scores(counts)
                if scores is None:
                    continue
                doc_s, ind_s = _resample_ratio(counts, draws)
                gold_metric = metric_name.replace("tag_f1_", "accuracy_").replace("label_", "recall_")
                docs_with_targets = (
                    int((pack_counts(gold_metric)[:, 0, 0, 1] > 0).sum())
                    if (task == "pos" or metric_name.startswith(("label_", "recall_")))
                    else None
                )
                key = dict(
                    task=task,
                    split=split,
                    dataset=dataset,
                    metric=metric_name,
                    documents=len(documents),
                    documents_with_targets=docs_with_targets,
                    classes=None,
                    members=None,
                    conditional_interval=len(doc_s) < draws,
                )
                _record_metric(tables, key, scores, doc_s, ind_s, VARIANTS_R2, run_ids, SEEDS_R2)
                if split == "test" and metric_name == PRIMARY[task]:
                    for i, j in combinations(range(len(VARIANTS_R2)), 2):
                        primary_samples[(task, split, dataset, metric_name, VARIANTS_R2[j], VARIANTS_R2[i])] = (
                            ind_s[:, j] - ind_s[:, i]
                        )
                if metric_name in (PRIMARY[task], "relaxed_f1", "partial_f1", "uas"):
                    p_c, c_c = pack_control(metric_name)
                    _compare_control(tables, task, split, dataset, metric_name, documents, p_c, c_c, draws)

            # derived macro F1 metrics aligned with Ulcar and Robnik-Sikonja (SiKDD 2021)
            macro_groups = []
            if task == "ner":
                macro_groups.append(("macro_f1", [f"label_{label}" for label in ner_labels]))
                macro_groups.append(("macro_f1_core", [f"label_{label}" for label in CORE_NER_LABELS]))
            elif task == "pos":
                all_tags = [f"tag_f1_{tag}" for tag in pos_tags]
                supported = [
                    f"tag_f1_{tag}"
                    for tag in pos_tags
                    if int((pack_counts(f"accuracy_{tag}")[:, 0, 0, 1] > 0).sum()) >= SUPPORTED_TAG_MIN_DOCS
                ]
                macro_groups.append(("macro_f1_all", all_tags))
                macro_groups.append(("macro_f1_supported", supported))

            for macro_name, members in macro_groups:
                member_counts = [pack_counts(m) for m in members]
                member_scores = [_pooled_scores(c) for c in member_counts]
                if not member_scores or any(s is None for s in member_scores):
                    raise ValueError(f"Missing macro support on {dataset} {split} {macro_name}")
                scores = np.stack(member_scores, axis=0).mean(axis=0)
                doc_s, ind_s = _resample_macro(member_counts, draws)
                key = dict(
                    task=task,
                    split=split,
                    dataset=dataset,
                    metric=macro_name,
                    documents=len(documents),
                    documents_with_targets=None,
                    classes=len(members),
                    conditional_interval=len(doc_s) < draws,
                    members=" ".join(m.removeprefix("label_").removeprefix("tag_f1_") for m in members),
                )
                _record_metric(tables, key, scores, doc_s, ind_s, VARIANTS_R2, run_ids, SEEDS_R2)
                if has_control:
                    p_list, c_list = zip(*(pack_control(m) for m in members), strict=True)
                    _compare_control_macro(tables, task, split, dataset, macro_name, documents, p_list, c_list, draws)

    _recommend(tables)
    if not validation_only:
        _apply_primary_multiplicity(tables, primary_samples)
        _agreement(tables)

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        save_table(rows, output / f"{name}.csv")


def get_args():
    parser = argparse.ArgumentParser(description="Compare Round 2 tuned duration runs.")
    parser.add_argument("--results", required=True, type=Path, help="Root of the Round 2 task run directories")
    parser.add_argument("--output", required=True, type=Path, help="Output table directory")
    parser.add_argument("--validation-only", action="store_true", help="Ignore test rows")
    return parser.parse_args()


def main():
    args = get_args()
    compare_r2(args.results, args.output, validation_only=args.validation_only)


if __name__ == "__main__":
    main()
