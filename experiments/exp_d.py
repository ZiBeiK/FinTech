"""Run the paired financial audits on frozen D candidates, one API call at a time."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from common.io_utils import ROOT, load_jsonl, public_sample
from modules.audit import ERROR_TYPES, PROMPTS, detect_hallucination

METHODS = tuple(PROMPTS)


def data_path(root, split, cohort):
    if cohort == "natural" and split != "test":
        raise ValueError("Natural candidates have only a test split")
    name = "audit_natural_test.jsonl" if cohort == "natural" else f"audit_{split}.jsonl"
    return root / "data/prepared" / name


def digest(content):
    return hashlib.sha256(content.encode()).hexdigest()


def input_digest(row):
    return digest(json.dumps([public_sample(row), row["candidate"]], sort_keys=True, ensure_ascii=False))


def version(root, method):
    paths = ["config.json", "common/llm_client.py", "modules/audit.py"]
    return digest(json.dumps([PROMPTS[method], *(digest((root / p).read_text(encoding="utf-8")) for p in paths)]))


def cohort_rows(path, split):
    rows = load_jsonl(path)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty, missing, or duplicate audit candidates: {path}")
    for row in rows:
        types = row["error_types"]
        if (row["split"] != split or type(row["is_error"]) is not bool
                or not isinstance(types, list) or bool(types) != row["is_error"]
                or set(types) - set(ERROR_TYPES) or row["candidate"]["status"] != "ok"):
            raise ValueError(f"Invalid labeled candidate: {row['id']}")
        public_sample(row)
    return rows


def summarize_calls(calls):
    def total(key):
        values = [c.get(key) for c in calls]
        return sum(values) if all(v is not None for v in values) else None

    return {"logical_calls": len(calls),
            "api_calls": sum(not c["cache_hit"] for c in calls) if all(type(c.get("cache_hit")) is bool for c in calls) else None,
            **{k: total(k) for k in ("input_tokens", "output_tokens", "latency_s")}}


def replace_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        for row in rows:
            temp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    Path(temp.name).replace(path)


def run_cohort(root, split, cohort, methods, limit, resume, judge):
    path = data_path(root, split, cohort)
    candidates = cohort_rows(path, split)
    source = {r["id"]: r for r in candidates}
    versions = {m: version(root, m) for m in METHODS}
    # The analysis step can join adjudicated labels to these same predictions.
    inputs = {r["id"]: input_digest(r) for r in candidates}
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    output = root / "results/D" / split / f"{cohort}.jsonl"
    records = {}
    for row in load_jsonl(output):
        key = row["id"], row["method"]
        if (key in records or key[0] not in source or key[1] not in METHODS
                or row["split"] != split or row["cohort"] != cohort
                or row["config_hash"] != versions[key[1]] or row["input_hash"] != inputs[key[0]]):
            raise ValueError(f"Duplicate, stale, or mismatched results in {output}. Preserve this run before starting a new version.")
        case = source[key[0]]
        if any(row[k] != case[k] for k in ("is_error", "error_types")):
            raise ValueError(f"Frozen labels changed for {key[0]}; use reviewed labels in the analysis step.")
        records[key] = row
    consecutive_errors = 0
    client_ready = False
    for row in candidates[:limit]:
        for method in methods:
            key = row["id"], method
            prior = records.get(key)
            if resume and prior and prior["status"] == "ok":
                continue
            if judge is detect_hallucination and not client_ready:
                # Check credentials before logging a request, only when one is needed.
                from common import llm_client
                client_ready = bool(llm_client.client)
            started = perf_counter()
            audit = judge(public_sample(row), row["candidate"], method)
            elapsed = perf_counter() - started
            calls = audit["calls"]
            past = [] if prior is None else [*prior.get("prior_attempts", []), {
                "status": prior["status"], "calls": prior["audit"]["calls"],
                "attempt_elapsed_s": prior["attempt_elapsed_s"], "recorded_at": prior["recorded_at"]}]
            all_calls = [c for attempt in past for c in attempt["calls"]] + calls
            reported_models = list(dict.fromkeys(c["model"] for c in all_calls if c.get("model")))
            records[key] = {
                **{k: row[k] for k in ("id", "parent_id", "split", "candidate", "is_error", "error_types")},
                "cohort": cohort, "dataset": row.get("dataset", "financebench"), "method": method,
                "audit": audit, "status": audit["status"], "prior_attempts": past,
                "config_hash": versions[method], "input_hash": inputs[row["id"]],
                "prompt_version": config["prompt_version"], "requested_model": config["model"],
                "model": reported_models[-1] if reported_models else None, "reported_models": reported_models,
                **summarize_calls(all_calls), "attempt_elapsed_s": elapsed,
                "elapsed_s": elapsed + sum(a["attempt_elapsed_s"] for a in past),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            replace_results(output, records.values())
            print(f"{split} {cohort} {row['id']} {method} {audit['status']}", flush=True)
            consecutive_errors = consecutive_errors + 1 if audit["status"] == "api_error" else 0
            if consecutive_errors >= 3:
                raise RuntimeError(f"Three consecutive API failures ({audit['reason']}). Results saved; resume after resolving the cause.")


def run(split, cohort=None, method=None, limit=None, resume=True, *, root=ROOT, judge=detect_hallucination):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    cohorts = [cohort] if cohort else (["synthetic", "natural"] if split == "test" else ["synthetic"])
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    # The shared LLM client uses a single temp filename per request. Serialize
    # D writers, including independent CLI invocations; a crash releases the lock.
    with closing(sqlite3.connect(cache / "audit_run.lock.sqlite3", timeout=0)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        for group in cohorts:
            run_cohort(root, split, group, [method] if method else METHODS, limit, resume, judge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--cohort", choices=("synthetic", "natural"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--limit", type=int, help="First N candidates per cohort, before resume filtering")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Skip completed audits and retry technical failures uniformly")
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
