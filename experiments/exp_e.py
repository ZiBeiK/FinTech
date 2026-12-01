"""Run FinTrust strategies against the frozen E sample IDs."""
import argparse
import json
from itertools import zip_longest
from time import perf_counter

from common.io_utils import ROOT, append_jsonl, config_hash, load_jsonl
from modules.controller import fintrust

METHOD = "E0_direct"
METHODS = {METHOD: "direct", "E1_full": "full", "E2_adaptive": "adaptive"}
MANIFEST = ROOT / "data/e_manifest.json"
RESULTS = ROOT / "results/E/dev"
VERSIONED_FILES = (
    "common/llm_client.py",
    "modules/grounding.py",
    "modules/controller.py",
    "modules/calculator.py",
    "modules/audit.py",
    "prompts/C2.txt",
    "prompts/D2.txt",
    "prompts/B2.txt",
    "experiments/exp_e.py",
)


def samples_for(split: str) -> list[dict]:
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))[split]
    groups = []
    for group, ids in frozen.items():
        rows = load_jsonl(MANIFEST.parent / "prepared" / f"{group}.jsonl")
        by_id = {row["id"]: row for row in rows}
        if len(by_id) != len(rows) or len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in {group}")
        if missing := set(ids) - by_id.keys():
            raise ValueError(f"Missing frozen IDs in {group}: {sorted(missing)}")
        selected = [by_id[sample_id] for sample_id in ids]
        if any(row["split"] != split for row in selected):
            raise ValueError(f"Unexpected split in {group}")
        groups.append(selected)
    return [row for batch in zip_longest(*groups) for row in batch if row is not None]


def digest_for(samples):
    version = [(ROOT / path).read_text(encoding="utf-8") for path in VERSIONED_FILES]
    return config_hash(json.dumps(samples, sort_keys=True), *version)


def latest_rows(directory, method, digest):
    latest = {}
    for row in load_jsonl(directory / f"{method}.jsonl"):
        if row["method"] == method and row["config_hash"] == digest:
            latest[row["id"]] = row
    return latest


def reused(record):
    if record is None:
        return None
    return {**record, "calls": [
        {**call, "cache_hit": True} if isinstance(call.get("cache_hit"), bool) else call
        for call in record["calls"]
    ]}


def run(limit: int | None = None, resume: bool = True, *, split="dev", method=METHOD) -> int:
    if limit is not None and (limit < 1 or split == "test"):
        raise ValueError("--limit must be positive and is only available for dev")
    samples = samples_for(split)
    digest = digest_for(samples)
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    directory = RESULTS if split == "dev" else RESULTS.parent
    latest = {name: latest_rows(directory, name, digest) for name in METHODS} if resume else {}
    methods = (method,) if method else tuple(METHODS)
    written = 0
    consecutive_errors = 0
    for sample in samples[:limit]:
        sample_id = sample["id"]
        saved = [latest.get(name, {}).get(sample_id, {}).get("raw_answer", {}) for name in METHODS]
        initial = next((reused({**raw["initial_answer"], "calls": raw["initial_calls"]})
                        for raw in saved if raw.get("initial_answer", {}).get("status") == "ok"), None)
        audit = next((reused(raw["initial_audit"]) for raw in saved
                      if (raw.get("initial_audit") or {}).get("status") == "ok"), None)
        for name in methods:
            if latest.get(name, {}).get(sample_id, {}).get("status") == "ok":
                continue
            result, row = run_one(sample, name, digest, config, initial, audit)
            append_jsonl(directory / f"{name}.jsonl", row)
            written += 1
            print(name, sample_id, row["status"], flush=True)
            if result["status"] == "api_error":
                consecutive_errors += 1
                if consecutive_errors >= 3 or len(methods) == 1:
                    raise RuntimeError(f"API failure saved for {sample_id}; resume after checking the provider.")
            else:
                consecutive_errors = 0
            if result.get("initial_answer", {}).get("status") == "ok":
                initial = reused({**result["initial_answer"], "calls": result["initial_calls"]})
            if (result.get("initial_audit") or {}).get("status") == "ok":
                audit = reused(result["initial_audit"])
    return written


def run_one(sample, name, digest, config, initial, audit):
    started = perf_counter()
    result = fintrust(sample, strategy=METHODS[name], **(
        {"initial": initial, "initial_audit": audit} if initial is not None or audit is not None else {}
    ))
    elapsed = perf_counter() - started
    calls = result["calls"]
    totals = {}
    for field in ("input_tokens", "output_tokens", "latency_s"):
        values = [call.get(field) for call in calls]
        totals[field] = sum(values) if values and None not in values else None

    cache_hits = [call.get("cache_hit") for call in calls]
    row = {
        **{key: sample[key] for key in ("id", "dataset", "split", "condition")},
        **totals,
        "method": name,
        "config_hash": digest,
        "prompt_version": config["prompt_version"],
        "baseline_revision": "b420b77",
        "prediction": result["answer"],
        "status": result["status"],
        "abstain": result["abstain"],
        "route": result["route"],
        "logical_calls": len(calls),
        "api_calls": cache_hits.count(False) if None not in cache_hits else None,
        "elapsed_s": elapsed,
        "model": next((call["model"] for call in reversed(calls) if call.get("model")), None),
        "raw_answer": result,
    }
    return result, row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    written = run(limit=args.limit, resume=args.resume, split=args.split, method=args.method)
    print(f"{args.split}: wrote {written} rows to {RESULTS if args.split == "dev" else RESULTS.parent}")


if __name__ == "__main__":
    main()
