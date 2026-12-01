"""Independently grade E predictions and build its experiment summaries."""
import argparse
import csv
import json
from collections import Counter
from itertools import groupby
from statistics import mean

from common.io_utils import ROOT, load_jsonl
from experiments import exp_e
from experiments.evaluate_b import apply_judgments, evaluate_b, review_id, run_judge

DIRECTORY = ROOT / "results/E"
FIGURES = ROOT / "figures"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def grade_input(row, answer, sample):
    # Identical answers to the same question share one method-blind evaluation.
    return {
        **evaluate_b(sample, answer), "method": "blind_E", "config_hash": row["config_hash"],
        "id": row["id"], "status": answer["status"], "abstain": answer["abstain"],
        "prediction": answer["answer"], "raw_answer": answer,
    }


def summarize(method, rows, grades):
    paired = [(row, grades[final], grades[initial]) for row, final, initial in rows]
    answered = [grade for row, grade, _ in paired if grade["status"] == "ok" and not grade["abstain"]]
    answerable = [(row, grade, initial) for row, grade, initial in paired if row["answerable"]]
    missing = [(row, grade) for row, grade, _ in paired if not row["answerable"]]
    initial_wrong = [(row, grade) for row, grade, initial in answerable
                     if initial["status"] == "ok" and initial["correct"] is False]
    initial_correct = [(row, grade) for row, grade, initial in answerable if initial["correct"] is True]
    hallucination_known = [g for g in answered if g["hallucination"] is not None]
    risk_known = [g for g in answered if g["correct"] is not None]
    token_rows = [r for r, _, _ in paired if r["input_tokens"] is not None and r["output_tokens"] is not None]
    latency_rows = [r for r, _, _ in paired if r["latency_s"] is not None]
    return {
        "method": method, "n": len(rows), "answerable_n": len(answerable), "missing_n": len(missing),
        "answered_n": len(answered), "hallucination_known_n": len(hallucination_known),
        "risk_known_n": len(risk_known),
        "ungraded_correct_n": sum(g["correct"] is None for _, g, _ in paired),
        "ungraded_hallucination_n": len(answered) - len(hallucination_known),
        "accuracy": fraction(sum(g["correct"] is True for _, g, _ in answerable), len(answerable)),
        "task_success": fraction(sum(g["correct"] is True for _, g, _ in paired), len(rows)),
        "hallucination_rate": fraction(sum(g["hallucination"] for g in hallucination_known), len(hallucination_known)),
        "coverage": fraction(len(answered), len(rows)),
        "selective_risk": fraction(sum(g["correct"] is False for g in risk_known), len(risk_known)),
        "answerable_coverage": fraction(sum(g["status"] == "ok" and not g["abstain"] for _, g, _ in answerable), len(answerable)),
        "technical_failures": sum(g["status"] != "ok" for _, g, _ in paired),
        "technical_failure_rate": fraction(sum(g["status"] != "ok" for _, g, _ in paired), len(rows)),
        "missing_correct_abstain": fraction(sum(g["correct"] is True for _, g in missing), len(missing)),
        "initial_wrong_n": len(initial_wrong),
        "correction_success": fraction(sum(g["correct"] is True for _, g in initial_wrong), len(initial_wrong)),
        "initial_correct_n": len(initial_correct),
        "regression": fraction(sum(g["status"] == "ok" and g["correct"] is False for _, g in initial_correct), len(initial_correct)),
        "mean_calls": mean(r["logical_calls"] for r, _, _ in paired),
        "mean_input_tokens": mean(r["input_tokens"] for r in token_rows) if token_rows else None,
        "mean_output_tokens": mean(r["output_tokens"] for r in token_rows) if token_rows else None,
        "mean_total_tokens": mean(r["input_tokens"] + r["output_tokens"] for r in token_rows) if token_rows else None,
        "missing_token_rows": len(rows) - len(token_rows),
        "mean_api_latency_s": mean(r["latency_s"] for r in latency_rows) if latency_rows else None,
        "missing_latency_rows": len(rows) - len(latency_rows),
        "recorded_network_calls": sum(r["api_calls"] for r, _, _ in paired if r["api_calls"] is not None),
        "unknown_network_rows": sum(r["api_calls"] is None for r, _, _ in paired),
        "total_elapsed_s": sum(r["elapsed_s"] for r, _, _ in paired),
    }


def risk_curve(rows, grades):
    eligible = []
    for row, _, initial in rows:
        audit = row["raw_answer"]["initial_audit"]
        grade = grades[initial]
        if audit and audit["risk"] is not None and grade["status"] == "ok" and not grade["abstain"]:
            eligible.append((audit["risk"], grade["correct"]))
    points = []
    answered = wrong = known = 0
    for risk, group in groupby(sorted(eligible, key=lambda item: item[0]), key=lambda item: item[0]):
        for _, correct in group:
            answered += 1
            wrong += correct is False
            known += correct is not None
        points.append({"threshold": risk, "coverage": answered / len(rows),
                       "risk": fraction(wrong, known), "answered": answered, "graded": known})
    return points


def plot(summaries, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    for item in summaries:
        x, y = item["mean_total_tokens"], item["accuracy"]
        if x is not None:
            ax.scatter(x, y, s=45, label=item["method"])
    ax.set(xlabel="Mean logical input + output tokens per question", ylabel="Answerable-question accuracy",
           title=f"FinTrust cost and accuracy ({summaries[0]['n']} questions per strategy)")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.savefig(FIGURES / "E1_cost_accuracy.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    valid = [p for p in points if p["risk"] is not None]
    ax.step([p["coverage"] for p in valid], [p["risk"] for p in valid], where="post", marker="o")
    ax.set(xlabel="Coverage of all test questions", ylabel="Selective risk among graded answers",
           title=f"Initial B2 answers screened by D risk ({summaries[0]['n']} questions)",
           xlim=(0, 1), ylim=(0, 1))
    fig.savefig(FIGURES / "E2_risk_coverage.png", dpi=300)
    plt.close(fig)


def analyze(judge=False):
    samples = exp_e.samples_for("test")
    indexed = {sample["id"]: sample for sample in samples}
    digest = exp_e.digest_for(samples)
    by_method, unique = {}, {}
    for method in exp_e.METHODS:
        latest = exp_e.latest_rows(DIRECTORY, method, digest)
        if set(latest) != set(indexed):
            raise RuntimeError(f"{method} has {len(latest)} of {len(indexed)} required test results")
        rows = []
        for sample in samples:
            row = latest[sample["id"]]
            raw = row["raw_answer"]
            final, initial = (grade_input(row, answer, sample)
                              for answer in (raw, raw["initial_answer"]))
            keys = [review_id(final), review_id(initial)]
            unique.update(zip(keys, (final, initial)))
            rows.append(({**row, "answerable": sample["answerable"]}, *keys))
        by_method[method] = rows

    if judge:
        run_judge(list(unique.values()), indexed, DIRECTORY)
    graded = apply_judgments(list(unique.values()), DIRECTORY)
    grades = {review_id(row): row for row in graded}
    review = {row["review_id"]: row for row in load_jsonl(DIRECTORY / "reviewed_labels.jsonl")}
    for key, entry in review.items():
        if key in grades:
            grades[key].update(entry["labels"], grade_source="manual_review")
    summaries = [summarize(method, rows, grades) for method, rows in by_method.items()]
    points = risk_curve(by_method["E1_full"], grades)
    write_csv(DIRECTORY / "summary.csv", summaries)
    write_csv(DIRECTORY / "risk_coverage.csv", points)
    with (DIRECTORY / "scored.jsonl").open("w", encoding="utf-8") as handle:
        for method, rows in by_method.items():
            for row, final, initial in rows:
                entry = {"id": row["id"], "method": method, "route": row["route"], "status": row["status"],
                         "final_review_id": final, "initial_review_id": initial}
                for key in ("correct", "hallucination", "evidence_supported", "grade_source"):
                    entry[key] = grades[final][key]
                entry["initial_correct"] = grades[initial]["correct"]
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    plot(summaries, points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", action="store_true", help="run method-blind grading and save separate receipts")
    analyze(parser.parse_args().judge)
