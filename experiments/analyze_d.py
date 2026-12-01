"""Evaluate D0/D2 offline. Predictions are paired by candidate ID; errors are positive."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from shutil import copyfile

from common.io_utils import ROOT, load_jsonl
from experiments.exp_d import data_path, input_digest, replace_results, version
from modules.audit import DIMENSIONS, ERROR_TYPES, predict_error, risk_score

GENERAL, MULTI = METHODS = ("D0_general", "D2_multi")
COST_FIELDS = ("logical_calls", "api_calls", "input_tokens", "output_tokens", "latency_s", "elapsed_s")


def binary_metrics(truth, predictions):
    if len(truth) != len(predictions) or any(type(v) is not bool for v in (*truth, *predictions)):
        raise ValueError("Expected aligned boolean labels and predictions")
    counts = Counter(zip(truth, predictions))
    tn, fp = counts[False, False], counts[False, True]
    fn, tp = counts[True, False], counts[True, True]
    # Match sklearn's zero_division=0 when there are observations. An empty set has no estimate.
    return dict(n=len(truth), tn=tn, fp=fp, fn=fn, tp=tp,
                precision=tp / max(tp + fp, 1) if truth else None,
                recall=tp / max(tp + fn, 1) if truth else None,
                f1=2 * tp / max(2 * tp + fp + fn, 1) if truth else None)


def index_results(expected, rows, cohort, split):
    frozen = {s["id"]: s for s in expected}
    if not frozen or len(frozen) != len(expected):
        raise ValueError(f"Missing, empty or duplicate frozen candidates: {cohort} / {split}")
    by_method = {method: {} for method in METHODS}
    for row in rows:
        method, sid = row["method"], row["id"]
        if method not in by_method or sid not in frozen or row["split"] != split or row["cohort"] != cohort:
            raise ValueError(f"Result outside the frozen cohort: {method} / {sid}")
        if sid in by_method[method]:
            raise ValueError(f"Duplicate result: {method} / {sid}")
        sample = frozen[sid]
        labels = row["error_types"]
        if (type(row["is_error"]) is not bool or row["is_error"] is not sample["is_error"]
                or set(labels) != set(sample["error_types"]) or set(labels) - set(ERROR_TYPES)
                or bool(labels) != row["is_error"] or len(labels) != len(set(labels))
                or row["parent_id"] != sample["parent_id"] or sample["split"] != split
                or row["candidate"]["abstain"] is not sample["candidate"]["abstain"]):
            raise ValueError(f"Candidate metadata differs from frozen labels: {method} / {sid}")
        for key in ("answer", "citations", "quotes", "calculation", "anchors"):
            if key in row["candidate"] and row["candidate"][key] != sample["candidate"].get(key):
                raise ValueError(f"Different candidate {key}: {method} / {sid}")
        audit = row["audit"]
        if row["status"] not in ("ok", "api_error", "parse_error", "tool_error") or audit["status"] != row["status"]:
            raise ValueError(f"Invalid status: {method} / {sid}")
        if row["status"] == "ok":
            if type(audit["is_error"]) is not bool:
                raise ValueError(f"Invalid binary prediction: {method} / {sid}")
            if method == MULTI:
                checks = audit["checks"]
                abstain = sample["candidate"]["abstain"]
                if (set(checks) != set(DIMENSIONS) or type(audit["insufficient_evidence"]) is not bool
                        or any(v not in ("pass", "fail", "unknown", "na") for v in checks.values())
                        or not isinstance(audit["error_types"], list) or set(audit["error_types"]) - set(ERROR_TYPES)
                        or type(audit["risk"]) not in (float, int)
                        or not isclose(audit["risk"], risk_score(checks))
                        or predict_error(checks, audit["insufficient_evidence"], abstain) is not audit["is_error"]):
                    raise ValueError(f"D2 decision does not match the frozen scoring rule: {sid}")
        by_method[method][sid] = row
    for method, indexed in by_method.items():
        if indexed.keys() != frozen.keys():
            raise ValueError(f"Incomplete run for {cohort} / {method}: {len(indexed)}/{len(frozen)}. "
                             "Finish the run before publishing metrics.")
    return by_method


def apply_reviews(samples, indexed, reviews, cohort, split):
    cases = [r for r in reviews if (r.get("cohort"), r.get("split")) == (cohort, split)]
    by_id = {r.get("id"): r for r in cases}
    if len(by_id) != len(cases) or by_id.keys() != {s["id"] for s in samples}:
        raise ValueError(f"Missing, extra or duplicate reviewed labels: {cohort} / {split}")
    reviewed = []
    for sample in samples:
        sid = sample["id"]
        row = by_id[sid]
        labels = row.get("error_types")
        reviewer_kind = row.get("reviewer_kind", "human")
        if (not isinstance(labels, list) or set(labels) - set(ERROR_TYPES)
                or len(set(labels)) != len(labels) or bool(labels) is not row.get("is_error")
                or not str(row.get("reviewer") or "").strip() or row.get("verdict") not in ("accept", "correct")
                or reviewer_kind not in ("human", "codex")
                or (reviewer_kind == "codex" and not str(row.get("review_note") or "").strip())
                or row.get("input_hash") != input_digest(sample)
                or row.get("source_is_error") is not sample["is_error"]
                or row.get("source_error_types") != sample["error_types"]
                or (row["verdict"] == "accept" and set(labels) != set(sample["error_types"]))
                or (row["verdict"] == "correct" and not str(row.get("review_note") or "").strip())):
            raise ValueError(f"Inconsistent reviewed label: {sid}")
        truth = {"is_error": row["is_error"], "error_types": labels}
        reviewed.append({**sample, **truth, "verification": {
            "reviewer_kind": reviewer_kind, "human_review": "confirmed" if reviewer_kind == "human" else "pending",
        }})
        for method in METHODS:
            indexed[method][sid] = {**indexed[method][sid], **truth}
    return reviewed


def summarize(expected, rows, cohort, split, reviews=None):
    indexed = index_results(expected, rows, cohort, split)
    frozen = {s["id"]: s for s in expected}
    if reviews is not None:
        expected = apply_reviews(expected, indexed, reviews, cohort, split)
    tables = defaultdict(list)
    valid = {m: {s for s, r in indexed[m].items() if r["status"] == "ok"} for m in METHODS}
    paired = valid[GENERAL] & valid[MULTI]
    # Natural errors can use the full taxonomy; show absent classes with n=0.
    types = tuple(t for t in ERROR_TYPES if cohort == "natural" or t in DIMENSIONS
                  or any(t in s["error_types"] for s in expected))
    base = {"split": split, "cohort": cohort, "label_source": "reviewed" if reviews is not None else "frozen"}
    n_confirmed = sum(s.get("verification", {}).get("human_review") == "confirmed" for s in expected)
    n_codex = sum(s.get("verification", {}).get("reviewer_kind") == "codex" for s in expected)
    for method in METHODS:
        attempts = list(indexed[method].values())
        for r in attempts:
            sid = r["id"]
            prediction = r["audit"]["is_error"] if r["status"] == "ok" else None
            entry = {
                **base, "method": method, "id": sid, "parent_id": r["parent_id"],
                "dataset": r.get("dataset", "financebench"), "status": r["status"],
                "reference_is_error": r["is_error"], "reference_error_types": r["error_types"],
                "predicted_error": prediction, "correct": None if prediction is None else prediction == r["is_error"],
                "paired_valid": sid in paired, "candidate_abstain": r["candidate"]["abstain"],
                "risk": r["audit"].get("risk"),
                **{k: r.get(k) for k in ("model", "prompt_version", "config_hash", "input_hash", *COST_FIELDS)},
                "raw_results_file": f"results/D/{split}/{cohort}.jsonl",
            }
            if frozen[sid]["is_error"] != r["is_error"] or frozen[sid]["error_types"] != r["error_types"]:
                entry.update(frozen_is_error=frozen[sid]["is_error"], frozen_error_types=frozen[sid]["error_types"])
            tables["method_rows"].append(entry)
        quality = dict(n_expected=len(expected), n_available=len(valid[method]),
                       n_technical=len(expected) - len(valid[method]), n_paired=len(paired),
                       n_human_confirmed=n_confirmed, n_codex_reviewed=n_codex)
        costs = {k: sum(r[k] for r in attempts) if all(r.get(k) is not None for r in attempts) else None
                 for k in COST_FIELDS}
        costs["n_missing_token_usage"] = sum(
            r.get("input_tokens") is None or r.get("output_tokens") is None for r in attempts)
        for scope, ids in (("paired", paired), ("available", valid[method])):
            selected = [indexed[method][s["id"]] for s in expected if s["id"] in ids]
            metrics = binary_metrics([r["is_error"] for r in selected], [r["audit"]["is_error"] for r in selected])
            key = {**base, "method": method, "scope": scope}
            tables["summary"].append({**key, **quality, **metrics,
                                      **{f"run_{k}": v for k, v in costs.items()}})
            tables["confusion_matrix"].append({**key, **{k: metrics[k] for k in ("n", "tn", "fp", "fn", "tp")}})
            for label in types:
                group = [r for r in selected if label in r["error_types"]]
                detected = sum(r["audit"]["is_error"] for r in group)
                tables["by_error_type"].append({**key, "error_type": label, "n": len(group), "detected": detected,
                                                "recall": detected / len(group) if group else None})

    # Attribution and ablation require only D2 to have returned valid checks.
    d2 = [indexed[MULTI][s["id"]] for s in expected if s["id"] in valid[MULTI]]
    for label in ("correct", *types):
        group = [r for r in d2 if label in (r["error_types"] or ["correct"])]
        for predicted_type in (*ERROR_TYPES, "no_type"):
            hits = sum(predicted_type in (r["audit"]["error_types"] or ["no_type"]) for r in group)
            tables["type_confusion"].append({
                **base, "true_type": label, "reported_type": predicted_type, "n_d2_valid": len(group),
                "cooccurrences": hits, "rate": hits / len(group) if group else None,
            })
    for label in types:
        group = [r for r in d2 if label in r["error_types"]]
        for dimension in DIMENSIONS:
            counts = Counter(r["audit"]["checks"][dimension] for r in group)
            tables["dimension_heatmap"].append({
                **base, "error_type": label, "dimension": dimension, "n_d2_valid": len(group),
                **{f"n_{v}": counts[v] for v in ("fail", "pass", "unknown", "na")},
                "fail_rate": counts["fail"] / len(group) if group else None,
            })

    for removed in ("none", *DIMENSIONS):
        rescored = []
        for row in d2:
            audit = row["audit"]
            checks = {k: v for k, v in audit["checks"].items() if k != removed}
            prediction = predict_error(checks, audit["insufficient_evidence"], row["candidate"]["abstain"])
            item = {**base, "id": row["id"], "parent_id": row["parent_id"], "omitted_dimension": removed,
                    "is_error": row["is_error"], "predicted_error": prediction, "risk": risk_score(checks),
                    "insufficient_evidence": audit["insufficient_evidence"]}
            rescored.append(item)
        metrics = binary_metrics([r["is_error"] for r in rescored], [r["predicted_error"] for r in rescored])
        tables["ablation"].append({**base, "omitted_dimension": removed, **metrics,
                                   "mean_risk": sum(r["risk"] for r in rescored) / len(rescored) if rescored else None})
        tables["risk_scores"].extend(rescored)
    return tables


def draw_figures(tables, figures):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    summaries = [r for r in tables["summary"] if r["scope"] == "paired"]
    cohorts = list(dict.fromkeys(r["cohort"] for r in summaries))
    figures.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(5.1 * len(cohorts), 3.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(cohorts), squeeze=False)[0]
    for ax, cohort in zip(axes, cohorts):
        pair = [r for r in summaries if r["cohort"] == cohort]
        for i, row in enumerate(pair):
            if not row["n"]:
                continue
            positions = np.arange(3) + (i - 0.5) * 0.38
            values = [row[k] for k in ("precision", "recall", "f1")]
            bars = ax.bar(positions, values, width=0.34, label=row["method"], color=("#45648B", "#188477")[i])
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=8, padding=3)
        if pair[0]["n"]:
            ax.legend(ncol=2, frameon=False, loc="upper center")
        else:
            ax.text(.5, .45, "No paired predictions", transform=ax.transAxes, ha="center")
        ax.set_title(f"{cohort.capitalize()} · {pair[0]['n']}/{pair[0]['n_expected']} paired\n"
                     f"Labels reviewed by Codex: {pair[0]['n_codex_reviewed']} · by people: {pair[0]['n_human_confirmed']}",
                     fontsize=11)
        ax.set_xticks(range(3), ["Precision", "Recall", "F1"])
        ax.set(ylabel="Score", ylim=(0, 1.27), yticks=[0, .25, .5, .75, 1])
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle(f"Financial error detection · {summaries[0]['split']}", fontweight="bold")
    fig.savefig(figures / "D1_detection_f1.png", dpi=300)

    fig = Figure(figsize=(5.6 * len(cohorts), 4.7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(cohorts), squeeze=False)[0]
    im = None
    for ax, cohort in zip(axes, cohorts):
        cells = [r for r in tables["dimension_heatmap"] if r["cohort"] == cohort]
        labels = list(dict.fromkeys(r["error_type"] for r in cells))
        lookup = {(r["error_type"], r["dimension"]): r for r in cells}
        if not labels:
            ax.text(.5, .5, "No labeled errors", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            continue
        grid = [[lookup[t, d]["fail_rate"] for d in DIMENSIONS] for t in labels]
        matrix = np.array(grid, dtype=float)
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.0%}" if np.isfinite(value) else "NA", ha="center", va="center",
                    color="white" if value > .55 else "#18314E")
        ticks = [f"{t} (n={lookup[t, DIMENSIONS[0]]['n_d2_valid']})" for t in labels]
        ax.set_yticks(range(len(labels)), ticks)
        ax.set_xticks(range(len(DIMENSIONS)), DIMENSIONS, rotation=25, ha="right")
        ax.set(title=f"{cohort.capitalize()} · D2_multi", xlabel="Dimension marked fail", ylabel="True error type")
    if im is not None:
        fig.colorbar(im, ax=list(axes), shrink=.8, format=PercentFormatter(1), label="Share marked fail")
    fig.suptitle(f"Five-dimensional audit · {summaries[0]['split']}", fontweight="bold")
    fig.savefig(figures / "D2_error_type_heatmap.png", dpi=300)


def analyze(split="test", cohort="all", root: Path = ROOT, reviewed_labels: Path | None = None, *, frozen=False):
    cohorts = ("synthetic", "natural") if split == "test" else ("synthetic",)
    if cohort != "all":
        if cohort not in cohorts:
            raise ValueError(f"No {cohort} cohort defined for {split}")
        cohorts = (cohort,)
    folder = root / "results" / "D" / split
    tables = defaultdict(list)
    seen_ids = set()
    signed = root / "results/D/reviewed_labels.jsonl"
    if split == "test" and not frozen and reviewed_labels is None and signed.is_file():
        reviewed_labels = signed
    reviews = load_jsonl(reviewed_labels) if reviewed_labels is not None else None
    for name in cohorts:
        dataset = data_path(root, split, name)
        inputs = folder / f"{name}.jsonl"
        if not dataset.exists() or not inputs.exists():
            raise ValueError(f"Missing frozen dataset or judge results for {name} / {split}: {dataset}, {inputs}")
        samples, predictions = load_jsonl(dataset), load_jsonl(inputs)
        hashes = {s["id"]: input_digest(s) for s in samples}
        if seen_ids.intersection(hashes):
            raise ValueError(f"Duplicate candidate IDs across cohorts: {name} / {split}")
        seen_ids.update(hashes)
        versions = {m: version(root, m) for m in METHODS}
        for r in predictions:
            if (r.get("config_hash") != versions.get(r["method"]) or r.get("input_hash") != hashes.get(r["id"])
                    or r["method"] not in versions or r["id"] not in hashes):
                raise ValueError(f"Stale or unknown judge inputs/version for {name} / {r['id']} / {r['method']}")
        group = summarize(samples, predictions, name, split, reviews)
        for key, values in group.items():
            tables[key].extend(values)
    figures = root / "figures" if split == "test" else root / "figures" / split
    if cohort != "all":
        folder = folder / cohort
        figures = figures / f"D_{cohort}"
    if frozen:
        folder = folder / "frozen"
        figures = figures / "D_frozen"
    folder.mkdir(parents=True, exist_ok=True)
    # A header-only risk table represents a completed run with zero usable D2 outputs.
    empty_headers = {
        "by_error_type": ("split", "cohort", "label_source", "method", "scope", "error_type", "n", "detected", "recall"),
        "dimension_heatmap": ("split", "cohort", "label_source", "error_type", "dimension", "n_d2_valid", "n_fail",
                              "n_pass", "n_unknown", "n_na", "fail_rate"),
        "risk_scores": ("split", "cohort", "label_source", "id", "parent_id", "omitted_dimension", "is_error",
                        "predicted_error", "risk", "insufficient_evidence"),
    }
    for name in ("summary", "confusion_matrix", "by_error_type", "type_confusion",
                 "dimension_heatmap", "ablation", "risk_scores"):
        values = tables[name]
        fields = values[0].keys() if values else empty_headers[name]
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    draw_figures(tables, figures)
    if split == "test" and cohort == "all" and not frozen:
        delivery = root / "results/D"
        for method in METHODS:
            replace_results(delivery / f"{method}.jsonl", (r for r in tables["method_rows"] if r["method"] == method))
        copyfile(folder / "summary.csv", delivery / "summary.csv")
    return folder / "summary.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--cohort", choices=("all", "synthetic", "natural"), default="all")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--reviewed-labels", type=Path,
                        help="Use this review export. Test runs default to results/D/reviewed_labels.jsonl when present.")
    labels.add_argument("--frozen-labels", action="store_true", help="Reproduce scores before adjudication")
    args = parser.parse_args()
    try:
        print(analyze(args.split, args.cohort, reviewed_labels=args.reviewed_labels, frozen=args.frozen_labels))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
