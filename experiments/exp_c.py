"""FinQA C1/C2 comparison on team-prepared samples."""
import argparse
import csv
import json
from pathlib import Path

from common.evaluator import evaluate
from common.io_utils import ROOT, append_jsonl, config_hash, load_jsonl, public_sample
from modules.calculator import numerical_verify

METHODS = ("C1_cot", "C2_tool")


def generate_cot(sample):
    from common.llm_client import call_llm
    from modules.baseline import coerce_answer

    calls = []
    prompt = (ROOT / "prompts/C1.txt").read_text(encoding="utf-8")
    user = json.dumps({"question": sample["question"], "context": sample["context"],
                       "evidence": [{"id": e["id"], "text": e["text"]} for e in sample["evidence"]]},
                      ensure_ascii=False)
    try:
        record = call_llm(prompt, user, json_mode=True)
        calls.append(record)
        answer = coerce_answer(record["data"], "C1_cot")
        if not answer["abstain"]:
            calc = answer["calculation"]
            steps = calc.get("steps") if isinstance(calc, dict) else None
            if not isinstance(steps, list) or not steps or not all(isinstance(s, str) and s.strip() for s in steps):
                raise ValueError("Expected brief calculation steps")
        return {**answer, "calls": calls}
    except (ValueError, KeyError, TypeError) as exc:
        status, error = "parse_error", str(exc)
    except Exception as exc:
        status, error = "api_error", type(exc).__name__
    return dict(answer="", abstain=False, calculation=None, citations=[], quotes=[],
                status=status, error=error, calls=calls)


def samples(split, limit):
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    ids = manifest["splits"]["finqa_" + split]["ids"]
    rows = load_jsonl(ROOT / f"data/prepared/finqa_{split}.jsonl")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
        raise ValueError("FinQA records and manifest IDs do not match")
    selected = [by_id[i] for i in ids[:limit]]
    for row in selected:
        if row["dataset"] != "finqa" or row["split"] != split or not row["gold_numeric"]:
            raise ValueError(f"Invalid FinQA record {row['id']}")
        public_sample(row)
    return selected


def write_summary(path, groups, planned):
    metrics = []
    for method, rows in groups.items():
        if not rows:
            continue
        n = len(rows)
        executed = sum(
            r["status"] == "ok" and not r["abstain"]
            and (r.get("raw_answer") or {}).get("calculation") is not None
            for r in rows
        )
        attempted = executed + sum(r["status"] == "tool_error" for r in rows)
        is_tool = method == "C2_tool"
        metrics.append(dict(method=method, planned=planned, evaluated=n,
                            correct=sum(r["correct"] is True for r in rows),
                            numerical_accuracy=sum(r["correct"] is True for r in rows) / n,
                            refusal_rate=sum(r["abstain"] for r in rows) / n,
                            technical_failures=sum(r["status"] != "ok" for r in rows),
                            tool_attempted=attempted if is_tool else "",
                            tool_executed=executed if is_tool else "",
                            tool_success_rate=executed / attempted if is_tool and attempted else "",
                            tool_execution_coverage=executed / n if is_tool else ""))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)


def run(split, records):
    from experiments.exp_a import make_row

    folder = ROOT / "results/C" / split
    folder.mkdir(parents=True, exist_ok=True)
    groups = {}
    for method, prompt in zip(METHODS, ("C1.txt", "C2.txt")):
        path = folder / f"{method}.jsonl"
        digest = config_hash(method, (ROOT / "prompts" / prompt).read_text(encoding="utf-8"),
                             Path(__file__).read_text(encoding="utf-8"),
                             (ROOT / "modules/calculator.py").read_text(encoding="utf-8"),
                             (ROOT / "common/evaluator.py").read_text(encoding="utf-8"))
        done = {r["id"]: r for r in load_jsonl(path)
                if r["config_hash"] == digest and r["status"] == "ok"}
        groups[method] = []
        for sample in records:
            row = done.get(sample["id"])
            if row is None:
                visible = public_sample(sample)
                answer = generate_cot(visible) if method == "C1_cot" else numerical_verify(visible, None)
                row = make_row(sample, answer, evaluate(sample, answer, method), method, digest)
                row.update(mode="standalone", steps=sample["steps"], raw_answer=answer)
                append_jsonl(path, row)
            groups[method].append(row)
    baseline = {r["id"]: r for r in load_jsonl(ROOT / "results/A/A1_context.jsonl")
                if r["dataset"] == "finqa" and r["split"] == split and r["method"] == "A1_context"}
    groups["C0_context"] = []
    for sample in records:
        previous = baseline.get(sample["id"])
        if previous is not None:
            candidate = {"answer": previous["prediction"], "status": previous["status"],
                         "abstain": previous["abstain"]}
            scored = evaluate(sample, candidate, "A1_context")
            groups["C0_context"].append(
                {**previous, "correct": scored["correct"], "needs_human": scored["needs_human"],
                 "hallucination": scored["hallucination"]}
            )
    from experiments.analyze_c import export_analysis

    write_summary(folder / "summary.csv", groups, len(records))
    export_analysis(split, records, groups, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Validate samples without model calls or results")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    records = samples(args.split, args.limit)
    if not records:
        parser.error("No FinQA records selected")
    if args.dry_run:
        print(json.dumps({"split": args.split, "count": len(records), "ids": [r["id"] for r in records]}))
        return
    run(args.split, records)


if __name__ == "__main__":
    main()
