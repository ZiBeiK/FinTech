"""Offline exports for the exact FinQA records selected by exp_c."""
import csv
import json
from collections import Counter
from pathlib import Path

from common.io_utils import ROOT


def step_group(steps):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError(f"Invalid reference-program step count: {steps!r}")
    return str(steps) if steps < 3 else "3+"


def accuracy_row(method, group, rows):
    total = len(rows)
    correct = sum(row["correct"] is True for row in rows)
    return {
        "method": method, "steps": group, "n": total, "correct": correct,
        "numerical_accuracy": correct / total if total else None,
        "refusals": sum(row["abstain"] for row in rows),
        "technical_failures": sum(row["status"] != "ok" for row in rows),
        "pending_review": sum(row["correct"] is None for row in rows),
    }


def draw_figures(folder, overall, grouped, counts):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    folder.mkdir(parents=True, exist_ok=True)
    colors = {"C0_context": "#667085", "C1_cot": "#487ab3", "C2_tool": "#167866"}
    methods = [row["method"] for row in overall]
    fig = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for index, row in enumerate(overall):
        method = row["method"]
        bars = ax.bar(index, row["numerical_accuracy"], width=0.55, color=colors[method])
        ax.bar_label(bars, labels=[f"{row['correct']}/{row['n']}"], padding=3)
    ax.set_xticks(range(len(methods)), methods)
    ax.set(ylabel="Numerical accuracy", ylim=(0, 1.12))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(folder / "C1_numerical_accuracy.png", dpi=300)

    fig = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    groups = ["1", "2", "3+"]
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        for position, group in enumerate(groups):
            row = grouped[method, group]
            if row["n"]:
                offset = (index - (len(methods) - 1) / 2) * width
                ax.bar(position + offset, row["numerical_accuracy"], width, color=colors[method])
        ax.bar([], [], color=colors[method], label=method)
    ax.set_xticks(range(3), [f"{group} (n={counts[group]})" for group in groups])
    ax.set(xlabel="Reference-program steps", ylabel="Numerical accuracy", ylim=(0, 1.08))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors[method], label=method) for method in methods])
    fig.savefig(folder / "C2_complexity.png", dpi=300)


def export_cases(folder, records, paired):
    # Candidate pairs come from standalone predictions; verify causes from evidence.
    errors, gains = [], []
    for record in records:
        sid = record["id"]
        c1, c2 = paired["C1_cot"][sid], paired["C2_tool"][sid]
        case = {
            "id": sid, "question": record["question"], "evidence": record["evidence"],
            "gold_answer": record["gold_answer"], "gold_program": record["gold_program"],
            "steps": record["steps"],
            "predictions": {method: {"prediction": index[sid]["prediction"],
                                     "status": index[sid]["status"], "correct": index[sid]["correct"],
                                     "abstain": index[sid]["abstain"],
                                     "error": index[sid].get("error"),
                                     "calculation": index[sid].get("raw_answer", {}).get("calculation")}
                            for method, index in paired.items()},
        }
        if c1["correct"] is False and c2["correct"] is True:
            gains.append(case)
        if c1["correct"] is False or c2["correct"] is False:
            errors.append(case)
    # Include tool failures first so improvements cannot displace every failure.
    errors.sort(key=lambda case: case["predictions"]["C2_tool"]["correct"] is not False)
    for name, cases in (("error_cases", errors[:10]), ("c1_wrong_c2_correct", gains[:1])):
        with (folder / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case, ensure_ascii=False) + "\n")


def export_analysis(split, records, results, folder: Path):
    lookup = {row["id"]: row for row in records}
    counts = Counter(step_group(row["steps"]) for row in records)
    overall, grouped, paired = [], {}, {}
    for method in ("C0_context", "C1_cot", "C2_tool"):
        index = {row["id"]: row for row in results[method]}
        if method == "C0_context" and index.keys() != lookup.keys():
            continue  # Plot paired cohorts only. Summary CSV reports baseline availability.
        if index.keys() != lookup.keys():
            raise ValueError(f"Incomplete result set for {method}")
        paired[method] = index
        overall.append(accuracy_row(method, "all", list(index.values())))
        for group in ("1", "2", "3+"):
            subset = [row for sid, row in index.items() if step_group(lookup[sid]["steps"]) == group]
            grouped[method, group] = accuracy_row(method, group, subset)

    with (folder / "by_steps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=overall[0].keys())
        writer.writeheader()
        writer.writerows(grouped.values())
    export_cases(folder, records, paired)
    figure_dir = ROOT / "figures" if split == "test" else ROOT / "figures" / split
    draw_figures(figure_dir, overall, grouped, counts)
