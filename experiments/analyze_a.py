"""根据 results/A 计算配对准确率并画图。没有真实结果时不生成图。"""

import csv
import json
from collections import Counter
from pathlib import Path

from common.io_utils import ROOT, load_jsonl

RESULTS = ROOT / "results" / "A"
FIGURES = ROOT / "figures"
CONDITIONS = ("temporal", "entity", "unit")


def accuracy(rows: list[dict]) -> dict:
    judged = [row for row in rows if row.get("correct") is not None]
    correct = sum(1 for row in judged if row["correct"] is True)
    return {
        "n": len(rows),
        "n_judged": len(judged),
        "n_correct": correct,
        "n_needs_human": sum(1 for row in rows if row.get("needs_human")),
        "n_technical_failure": sum(1 for row in rows if row.get("status") != "ok"),
        "n_abstain": sum(1 for row in rows if row.get("abstain")),
        "accuracy": None if not judged else correct / len(judged),
    }


def paired_drop(clean_rows: list[dict], stress_rows: list[dict]) -> list[dict]:
    clean = {
        row["id"]: row
        for row in clean_rows
        if row.get("dataset") == "financebench" and row.get("correct") is not None
    }
    summaries = []
    for condition in CONDITIONS:
        pairs = []
        for row in stress_rows:
            if row.get("condition") != condition or row.get("correct") is None:
                continue
            parent = clean.get(row.get("parent_id"))
            if parent is None:
                continue
            pairs.append((parent, row))
        if not pairs:
            summaries.append({
                "condition": condition,
                "n_pairs": 0,
                "clean_accuracy": None,
                "perturbed_accuracy": None,
                "drop_pp": None,
            })
            continue
        clean_acc = sum(parent["correct"] is True for parent, _row in pairs) / len(pairs)
        perturbed_acc = sum(row["correct"] is True for _parent, row in pairs) / len(pairs)
        summaries.append({
            "condition": condition,
            "n_pairs": len(pairs),
            "clean_accuracy": clean_acc,
            "perturbed_accuracy": perturbed_acc,
            "drop_pp": (clean_acc - perturbed_acc) * 100,
        })
    return summaries


def write_summary(clean_rows: list[dict], stress_rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "slice", "condition", "n", "n_judged", "n_correct", "n_needs_human",
        "n_technical_failure", "n_abstain", "accuracy", "paired_clean_accuracy", "drop_pp",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for dataset in ("financebench", "finqa"):
            subset = [row for row in clean_rows if row.get("dataset") == dataset and row.get("condition", "clean") == "clean"]
            stats = accuracy(subset)
            writer.writerow({
                "slice": dataset,
                "condition": "clean",
                "paired_clean_accuracy": "",
                "drop_pp": "",
                **stats,
            })
        for item in paired_drop(clean_rows, stress_rows):
            writer.writerow({
                "slice": "financebench_paired",
                "condition": item["condition"],
                "n": item["n_pairs"],
                "n_judged": item["n_pairs"],
                "n_correct": "",
                "n_needs_human": "",
                "n_technical_failure": "",
                "n_abstain": "",
                "accuracy": item["perturbed_accuracy"],
                "paired_clean_accuracy": item["clean_accuracy"],
                "drop_pp": item["drop_pp"],
            })


def write_label_sheet(rows: list[dict], path: Path) -> None:
    pending = [
        row for row in rows
        if row.get("needs_human") or row.get("correct") is False
    ]
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in pending:
            handle.write(json.dumps({
                "id": row["id"],
                "parent_id": row.get("parent_id"),
                "dataset": row.get("dataset"),
                "condition": row.get("condition"),
                "question_type": row.get("question_type"),
                "prediction": row.get("prediction"),
                "correct": row.get("correct"),
                "error_types": [],
            }, ensure_ascii=False) + "\n")


def plot(clean_rows: list[dict], stress_rows: list[dict], labels: list[dict]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []
    paired = paired_drop(clean_rows, stress_rows)
    if any(item["n_pairs"] for item in paired):
        figure, axis = plt.subplots(figsize=(8, 4.5))
        labels_x = [item["condition"] for item in paired]
        clean_vals = [0 if item["clean_accuracy"] is None else item["clean_accuracy"] for item in paired]
        pert_vals = [0 if item["perturbed_accuracy"] is None else item["perturbed_accuracy"] for item in paired]
        positions = range(len(labels_x))
        axis.bar([pos - 0.18 for pos in positions], clean_vals, width=0.36, label="clean paired")
        axis.bar([pos + 0.18 for pos in positions], pert_vals, width=0.36, label="perturbed")
        axis.set_xticks(list(positions), labels_x)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Accuracy")
        counts = ", ".join(f"{item['condition']} n={item['n_pairs']}" for item in paired)
        axis.set_title(f"A1 paired stress accuracy ({counts})")
        axis.legend()
        figure.tight_layout()
        output = FIGURES / "A1_stress_accuracy.png"
        figure.savefig(output, dpi=300)
        plt.close(figure)
        written.append(output)

    counts = Counter(error for row in labels for error in row.get("error_types") or [])
    if counts:
        figure, axis = plt.subplots(figsize=(8, 4.5))
        names = list(counts.keys())
        axis.bar(names, [counts[name] for name in names])
        axis.set_ylabel("Count")
        axis.set_title(f"A2 error type counts (n={sum(counts.values())} labels, multi-label)")
        figure.tight_layout()
        output = FIGURES / "A2_error_distribution.png"
        figure.savefig(output, dpi=300)
        plt.close(figure)
        written.append(output)
    return written


def main():
    clean_path = RESULTS / "A1_context.jsonl"
    stress_path = RESULTS / "stress.jsonl"
    if not clean_path.exists() and not stress_path.exists():
        print("还没有 results/A 的正式结果，未生成汇总和图。")
        return
    clean_rows = load_jsonl(clean_path)
    stress_rows = load_jsonl(stress_path)
    write_summary(clean_rows, stress_rows, RESULTS / "summary.csv")
    sheet = RESULTS / "to_label.jsonl"
    write_label_sheet(clean_rows + stress_rows, sheet)
    labels = load_jsonl(RESULTS / "error_labels.jsonl")
    written = plot(clean_rows, stress_rows, labels)
    print("写出", RESULTS / "summary.csv")
    print("待人工标注", sheet, "完成后另存为 results/A/error_labels.jsonl")
    print("图", [str(path) for path in written] or "配对样本还不足以画图")


if __name__ == "__main__":
    main()
