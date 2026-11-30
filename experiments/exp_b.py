"""Run the paired FinanceBench grounding experiment from the project root."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from common.io_utils import ROOT, append_jsonl, config_hash, load_jsonl, public_sample

METHODS = ("B0_context", "B1_strict", "B2_anchored")
DATASETS = ("financebench", "stress", "missing")
STRESS = ("temporal", "entity", "unit")
PROMPTS = dict(zip(METHODS, ("A1_context.txt", "B1.txt", "B2.txt")))
ARCHIVE_RAW = "results/A/for_b/A1_financebench_clean_and_stress.jsonl"
# A's legacy config_hash excludes the prompt, generator and source evidence.
# Pin the A1 release and its separate evidence export. The exported cache_file
# for every ID was checked against the original shared client's request hash.
ARCHIVE_INPUTS = {
    "prompts/A1_context.txt": "5855489a3326f92a9aeb947c04685cf24ea1d5bed6aaac2a6c9955e96d4eda8f",
    "modules/baseline.py": "8ea2e67c880d3b08f25442d3b8aaa4481987687d49ad82ee53257981f228cc33",
    "data/prepared/financebench_test.jsonl": "745b9af142502032b8d3df2a9a7f03ab6b30baecc9f6efe6e64f3d290b7c03b9",
    "data/prepared/stress_test.jsonl": "65a721c3744349a2cd2f31ba8e30254c79bec4345e959d31d88dbfd0d3ade4d1",
    ARCHIVE_RAW: "01edd47c18af6d86103a55fb838a478e2f107e09a3c75412082ef10562f46e9d",
}


def file_hash(path: Path) -> str:
    # Git can check out text using CRLF; the model reads normalized newlines.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def result_dir(split: str) -> Path:
    base = ROOT / "results" / "B"
    return base if split == "test" else base / split


def dataset_path(group: str, split: str) -> Path:
    return ROOT / "data" / "prepared" / f"{group}_{split}.jsonl"


def methods_for(sample: dict) -> tuple[str, ...]:
    return METHODS if sample["condition"] == "clean" else (METHODS[0], METHODS[2])


def samples_for(split: str) -> list[dict]:
    """Validate A's frozen cohorts before applying debug limits."""
    if split not in ("test", "dev"):
        raise ValueError(f"Unknown split {split!r}")
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    all_rows = []
    clean_ids = set()
    for group in DATASETS:
        path = dataset_path(group, split)
        rows = load_jsonl(path)
        ids = {r["id"] for r in rows}
        if not rows or len(rows) != len(ids):
            raise ValueError(f"Missing or duplicate records in {path}")
        section = f"{group}_{split}"
        if group == "financebench":
            expected = manifest["splits"][section]
            if ids != set(expected["ids"]) or len(rows) != expected["n"]:
                raise ValueError(f"Clean IDs or count disagree with the manifest: {path}")
            if split == "test" and len(rows) != manifest["autograded_test"][section]:
                raise ValueError(f"Rebuilt test count disagrees with {path}")
            clean_ids = ids
            conditions = ("clean",)
        else:
            expected = manifest["stress"]["splits"][section]
            parents = {r["parent_id"] for r in rows}
            if (ids != set(expected["ids"]) or len(rows) != expected["n"]
                    or parents != set(expected["parent_ids"]) or not parents <= clean_ids):
                raise ValueError(f"Variant IDs/parents disagree with the manifest: {path}")
            conditions = STRESS if group == "stress" else ("missing",)
            if len(rows) != len(parents) * len(conditions):
                raise ValueError(f"Incomplete parent/condition matrix in {path}")
        for row in rows:
            condition, parent = row["condition"], row["parent_id"]
            expected_id = parent if condition == "clean" else f"{parent}__{condition}"
            if (row["dataset"] != "financebench" or row["split"] != split
                    or condition not in conditions or row["id"] != expected_id
                    or row["answerable"] is not (condition != "missing")):
                raise ValueError(f"Inconsistent metadata for {row['id']} in {path}")
            public_sample(row)  # validate public fields up front
        all_rows.extend(rows)
    return all_rows


def method_digest(method: str, split: str) -> str:
    """Bind resumed results to the prompt, generator and exact shared inputs."""
    files = [
        ROOT / "prompts" / PROMPTS[method],
        ROOT / "modules" / ("baseline.py" if method == METHODS[0] else "grounding.py"),
        ROOT / "common" / "llm_client.py",
        *(dataset_path(group, split) for group in DATASETS),
    ]
    if method == METHODS[0] and split == "test":
        files += [ROOT / "results" / "A" / name for name in ("A1_context.jsonl", "stress.jsonl")]
    return config_hash(method, split, *(file_hash(path) for path in files))


def latest_rows(split: str, method: str, digest: str | None = None) -> dict[str, dict]:
    """Read the most recent successful attempt, or the latest failure if none."""
    digest = digest or method_digest(method, split)
    selected = {}
    for row in load_jsonl(result_dir(split) / f"{method}.jsonl"):
        if row["method"] != method or row["split"] != split or row["config_hash"] != digest:
            continue
        previous = selected.get(row["id"])
        if row["status"] == "ok" or previous is None or previous["status"] != "ok":
            selected[row["id"]] = row
    return selected


def archived_baselines(samples: list[dict], config: dict) -> dict[str, dict]:
    """Check the complete A1 pairing/configuration before reusing any outcome."""
    for path, expected in ARCHIVE_INPUTS.items():
        if file_hash(ROOT / path) != expected:
            raise ValueError(f"Released A1 inputs have changed; verify the matching A archive: {path}")
    output = {}
    expected_hash = config_hash("A1_context")
    for name, conditions in (("A1_context.jsonl", ("clean",)), ("stress.jsonl", STRESS)):
        expected = {s["id"]: s for s in samples if s["condition"] in conditions}
        path = ROOT / "results" / "A" / name
        candidates = {}
        for row in load_jsonl(path):
            if (row["dataset"] != "financebench" or row["split"] != "test"
                    or row["method"] != "A1_context" or row["config_hash"] != expected_hash):
                continue
            if row["status"] == "ok":
                candidates[row["id"]] = row
        if set(candidates) != set(expected):
            raise ValueError(f"A1 IDs or configuration do not match the frozen B comparison: {path}")
        for sample_id, row in candidates.items():
            sample = expected[sample_id]
            if (row["condition"] != sample["condition"] or row["parent_id"] != sample["parent_id"]
                    or row["prompt_version"] != config["prompt_version"] or row["model"] != config["model"]):
                raise ValueError(f"Incompatible A1 metadata for {sample_id}: {path}")
        output.update(candidates)
    raw_rows = load_jsonl(ROOT / ARCHIVE_RAW)
    raw_ids = {r["id"] for r in raw_rows}
    if len(raw_rows) != len(raw_ids) or raw_ids != set(output):
        raise ValueError("A1 evidence export does not contain exactly one record per archived ID")
    cache_files = set()
    for raw in raw_rows:
        row = output[raw["id"]]
        cache_file = raw["cache_file"]
        if (raw["answer"] != row["prediction"] or raw["abstain"] is not row["abstain"]
                or not re.fullmatch(r"[0-9a-f]{64}\.json", cache_file) or cache_file in cache_files):
            raise ValueError(f"A1 evidence export conflicts with the archived response: {row['id']}")
        cache_files.add(cache_file)
        row["raw_export"] = raw
    return output


def archived_record(sample: dict, source: dict) -> dict:
    from experiments.evaluate_b import evaluate_b

    exported = source["raw_export"]
    answer = {k: exported[k] for k in ("answer", "abstain", "citations", "quotes")}
    answer["status"] = source["status"]
    metrics = evaluate_b(sample, answer)
    name = "A1_context.jsonl" if sample["condition"] == "clean" else "stress.jsonl"
    # The export contains the original answer and references, not API receipts.
    raw_hash = hashlib.sha256(json.dumps(exported, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        **metrics,
        "prediction": answer["answer"], "status": answer["status"], "abstain": answer["abstain"],
        **{k: source[k] for k in ("input_tokens", "output_tokens", "logical_calls", "latency_s", "model")},
        "api_calls": 0, "raw_answer": answer, "source": f"results/A/{name}",
        "archive_raw_source": ARCHIVE_RAW, "archive_cache_file": exported["cache_file"],
        "archive_raw_hash": raw_hash,
        "archive_config_hash": source["config_hash"], "archive_api_calls": source.get("api_calls"),
        "archive_correct": source["correct"], "archive_citation_valid": source.get("citation_valid"),
        "archive_evidence_supported": source.get("evidence_supported"), "error": source.get("error"),
    }


def hydrate_archive(path: Path, samples: list[dict], archive: dict, digest: str) -> int:
    """Attach A's released references to historical imports without adding attempts."""
    if not path.exists():
        return 0
    data = load_jsonl(path)
    by_id = {s["id"]: s for s in samples}
    count = 0
    for index, previous in enumerate(data):
        key = previous["id"]
        if (previous["method"] != METHODS[0] or previous["split"] != "test"
                or previous["config_hash"] != digest or key not in archive
                or previous["source"] == "generation"):
            continue
        updated = archived_record(by_id[key], archive[key])
        immutable = ("source", "status", "abstain", "prediction", "model", "archive_config_hash",
                     "input_tokens", "output_tokens", "logical_calls", "api_calls", "latency_s")
        if any(previous[k] != updated[k] for k in immutable):
            raise ValueError(f"Stored B0 history does not match the A1 release: {key}")
        if previous.get("archive_raw_hash") is not None:
            if any(previous.get(k) != updated[k] for k in
                   ("raw_answer", "archive_raw_source", "archive_raw_hash", "archive_cache_file")):
                raise ValueError(f"Previously imported A1 evidence differs from the release: {key}")
            continue
        if previous["raw_answer"] is not None:
            raise ValueError(f"Refusing to overwrite an unattributed raw answer: {key}")
        data[index] = {**previous, **updated}
        count += 1
    if count:
        # A single atomic replacement preserves run order, timestamps and every
        # paid generation attempt, even if serialization fails halfway through.
        temp = None
        try:
            with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                for row in data:
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            temp.chmod(path.stat().st_mode & 0o777)
            temp.replace(path)
        finally:
            if temp:
                temp.unlink(missing_ok=True)
    return count


def generate_answer(sample: dict, method: str) -> dict:
    visible = public_sample(sample)
    if method == "B0_context":
        from modules.baseline import generate
        return generate(visible, "A1_context")
    from modules.grounding import grounded_generate, strict_generate
    return strict_generate(visible) if method == "B1_strict" else grounded_generate(visible)


def generated_record(sample: dict, method: str) -> dict:
    from experiments.evaluate_b import evaluate_b

    answer = generate_answer(sample, method)
    calls = answer["calls"]
    lost_baseline_attempt = method == "B0_context" and answer["status"] == "api_error"
    if lost_baseline_attempt:
        # SDK error bodies may echo the supplied credential. Keep an HTTP
        # status if available, never the unstructured provider response.
        error = answer.get("error") or ""
        if error in ("Empty or truncated model output", "Expected JSON object") or re.fullmatch(
            r".+: line \d+ column \d+ \(char \d+\)", error
        ):
            answer = {**answer, "status": "parse_error", "error": "Malformed or truncated A1 response"}
        else:
            http = re.search(r"\bError code:\s*([45]\d{2})\b", error)
            safe_error = f"A1 request failed (HTTP {http[1]})" if http else "A1 request failed"
            answer = {**answer, "error": safe_error}
    # A's baseline catches exceptions before adding a call log to Answer.
    def total(field):
        values = [call.get(field) for call in calls]
        return None if lost_baseline_attempt or not values or None in values else sum(values)

    network_count_known = not lost_baseline_attempt and all(isinstance(c.get("cache_hit"), bool) for c in calls)
    return {
        **evaluate_b(sample, answer),
        "prediction": answer["answer"], "status": answer["status"], "abstain": answer["abstain"],
        "input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"),
        "latency_s": total("latency_s"), "logical_calls": len(calls) + int(lost_baseline_attempt),
        "api_calls": sum(call["cache_hit"] is False for call in calls) if network_count_known else None,
        "model": next((c["model"] for c in reversed(calls) if c.get("model")), None),
        "raw_answer": answer, "source": "generation", "error": answer.get("error"),
    }


def run(split: str = "test", method: str | None = None, limit: int | None = None,
        resume: bool = True, reuse_only: bool = False) -> int:
    if method is not None and method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if reuse_only and (split != "test" or method not in (None, METHODS[0])):
        raise ValueError("--reuse-only requires the test split and B0_context")
    rows = samples_for(split)
    methods = (METHODS[0],) if reuse_only else (method,) if method else METHODS
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    archive = archived_baselines(rows, config) if split == "test" and METHODS[0] in methods else {}
    digests = {m: method_digest(m, split) for m in methods}
    if archive:
        hydrated = hydrate_archive(result_dir(split) / f"{METHODS[0]}.jsonl", rows, archive, digests[METHODS[0]])
        if hydrated:
            print(f"Recovered original A1 references for {hydrated} archived rows; no new calls.", flush=True)
    finished = {
        m: {key for key, r in latest_rows(split, m, digests[m]).items() if r["status"] == "ok"}
        if resume else set() for m in methods
    }
    # Slice unique questions before filtering completed rows, so repeating a
    # --limit smoke run cannot silently advance to another set of questions.
    selected = [s for s in rows if any(m in methods_for(s) for m in methods)
                and (not reuse_only or s["id"] in archive)][:limit]
    written = 0
    api_errors = 0
    for sample in selected:
        for m in methods_for(sample):
            if m not in methods or sample["id"] in finished[m]:
                continue
            started = perf_counter()
            source = archive.get(sample["id"]) if m == METHODS[0] else None
            result = archived_record(sample, source) if source else generated_record(sample, m)
            row = {
                **{k: sample[k] for k in ("id", "parent_id", "dataset", "condition", "split",
                                           "question_type", "answerable")},
                **result,
                "method": m, "config_hash": digests[m], "prompt_version": config["prompt_version"],
                "requested_model": config["model"],
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": perf_counter() - started,
            }
            append_jsonl(result_dir(split) / f"{m}.jsonl", row)
            written += 1
            print(m, sample["id"], row["status"], flush=True)
            if row["status"] == "api_error":
                api_errors += 1
                if api_errors >= 3:
                    raise RuntimeError("Three consecutive API failures saved. Check the provider and resume.")
            elif source is None:
                api_errors = 0
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--limit", type=int, help="first N eligible questions, across methods")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse-only", action="store_true", help="import archived A1 test answers offline")
    args = parser.parse_args()
    written = run(args.split, args.method, args.limit, args.resume, args.reuse_only)
    print(f"{args.split}: wrote {written} rows to {result_dir(args.split)}")
    if args.method is None and args.limit is None and not args.reuse_only:
        from experiments.analyze_b import analyze
        analyze(args.split)


if __name__ == "__main__":
    main()
