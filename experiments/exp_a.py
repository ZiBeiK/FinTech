import argparse
import json
from pathlib import Path

from common.evaluator import evaluate
from common.io_utils import ROOT, append_jsonl, config_hash, load_jsonl, public_sample
from common.llm_client import CFG
from modules.baseline import canonical_method, generate

DATASETS = {
    "dev": [
        "data/prepared/financebench_dev.jsonl",
        "data/prepared/finqa_dev.jsonl",
        "data/prepared/stress_dev.jsonl",
    ],
    "test": [
        "data/prepared/financebench_test.jsonl",
        "data/prepared/finqa_test.jsonl",
        "data/prepared/stress_test.jsonl",
    ],
}


def result_path(method: str, condition: str) -> Path:
    if method == "A1_context" and condition != "clean":
        name = "stress.jsonl"
    else:
        name = f"{method}.jsonl"
    return ROOT / "results" / "A" / name


def finished_ids(path: Path, method: str, digest: str) -> set[str]:
    done = set()
    for row in load_jsonl(path):
        if row.get("status") == "ok" and row.get("method") == method and row.get("config_hash") == digest:
            done.add(row["id"])
    return done


def call_usage(calls: list[dict]) -> dict:
    def total(key: str):
        values = [call.get(key) for call in calls]
        if not values or any(value is None for value in values):
            return None
        return sum(values)

    return {
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "logical_calls": len(calls),
        "api_calls": sum(1 for call in calls if not call.get("cache_hit")),
        "latency_s": total("latency_s"),
        "model": calls[-1].get("model") if calls else None,
    }


def make_row(sample: dict, answer: dict, evaluation: dict, method: str, digest: str) -> dict:
    usage = call_usage(answer.get("calls") or [])
    return {
        "id": sample["id"],
        "parent_id": sample.get("parent_id", sample["id"]),
        "method": method,
        "dataset": sample["dataset"],
        "condition": sample.get("condition", "clean"),
        "split": sample["split"],
        "question_type": sample["question_type"],
        "prediction": evaluation["prediction"],
        "correct": evaluation["correct"],
        "hallucination": evaluation["hallucination"],
        "abstain": evaluation["abstain"],
        "status": evaluation["status"],
        "needs_human": evaluation["needs_human"],
        "citation_valid": evaluation["citation_valid"],
        "evidence_supported": evaluation["evidence_supported"],
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "logical_calls": usage["logical_calls"],
        "api_calls": usage["api_calls"],
        "latency_s": usage["latency_s"],
        "model": usage["model"],
        "prompt_version": CFG["prompt_version"],
        "config_hash": digest,
        "risk": None,
        "route": None,
        "error": answer.get("error"),
    }


def failure_row(sample: dict, method: str, digest: str, exc: Exception) -> dict:
    return {
        "id": sample.get("id"),
        "parent_id": sample.get("parent_id", sample.get("id")),
        "method": method,
        "dataset": sample.get("dataset"),
        "condition": sample.get("condition", "clean"),
        "split": sample.get("split"),
        "question_type": sample.get("question_type"),
        "prediction": "",
        "correct": False,
        "hallucination": None,
        "abstain": False,
        "status": "api_error",
        "needs_human": False,
        "citation_valid": None,
        "evidence_supported": None,
        "input_tokens": None,
        "output_tokens": None,
        "logical_calls": 0,
        "api_calls": 0,
        "latency_s": None,
        "model": None,
        "prompt_version": CFG["prompt_version"],
        "config_hash": digest,
        "risk": None,
        "route": None,
        "error": f"{type(exc).__name__}: {exc}",
    }


def run(split: str, method: str, limit: int | None, resume: bool) -> int:
    method = canonical_method(method)
    digest = config_hash(method)
    remaining = limit
    completed = 0
    for relative in DATASETS[split]:
        if method != "A1_context" and "stress_" in relative:
            continue
        path = ROOT / relative
        rows = load_jsonl(path)
        output = result_path(method, "stress" if "stress_" in relative else "clean")
        done = finished_ids(output, method, digest) if resume else set()
        for record in rows:
            if remaining is not None and remaining <= 0:
                return completed
            if resume and record["id"] in done:
                continue
            if remaining is not None:
                remaining -= 1
            try:
                answer = generate(public_sample(record), method)
                evaluation = evaluate(record, answer, method)
                append_jsonl(output, make_row(record, answer, evaluation, method, digest))
            except Exception as exc:
                append_jsonl(output, failure_row(record, method, digest, exc))
            completed += 1
            print(record["id"], flush=True)
    return completed


def parse_args():
    parser = argparse.ArgumentParser(description="运行成员 A 的基线实验")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--method", default="A1_context")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    count = run(args.split, args.method, args.limit, args.resume)
    print(json.dumps({"split": args.split, "method": canonical_method(args.method), "completed": count}))


if __name__ == "__main__":
    main()
