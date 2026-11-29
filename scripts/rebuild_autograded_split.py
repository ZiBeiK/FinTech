"""把 FinanceBench test 换成可自动判分的事实题，并用 FinQA 补足 180 道测试题。"""

from __future__ import annotations

import json
import random

from scripts.build_stress import build_all
from scripts.prepare_data import RAW, convert_financebench, convert_finqa, load_jsonl, write_jsonl
from scripts.build_stress import PREPARED, MANIFEST

CLEAN_TARGET = 120


def auto_financebench() -> tuple[list[dict], dict[str, dict]]:
    autos = []
    mapping = {}
    for record in load_jsonl(RAW / "financebench.jsonl"):
        sample, reason = convert_financebench(record)
        if reason or sample["question_type"] == "text":
            continue
        sample["split"] = "test"
        autos.append(sample)
        mapping[sample["id"]] = {
            "doc_name": record["doc_name"],
            "company": record["company"],
            "original_question_type": record.get("question_type"),
            "question_reasoning": record.get("question_reasoning"),
            "mapped_question_type": sample["question_type"],
        }
    for record in load_jsonl(RAW / "financebench.jsonl"):
        mapping.setdefault(record["financebench_id"], {
            "doc_name": record["doc_name"],
            "company": record["company"],
            "original_question_type": record.get("question_type"),
            "question_reasoning": record.get("question_reasoning"),
            "mapped_question_type": None,
        })
    autos.sort(key=lambda sample: sample["id"])
    return autos, mapping


def text_dev(test_docs: set[str]) -> list[dict]:
    rows = []
    for record in load_jsonl(RAW / "financebench.jsonl"):
        if record.get("doc_name") in test_docs:
            continue
        sample, reason = convert_financebench(record)
        if reason or sample["question_type"] != "text":
            continue
        sample["split"] = "dev"
        rows.append(sample)
    rows.sort(key=lambda sample: sample["id"])
    return rows[:20]


def extend_finqa(target: int) -> list[dict]:
    existing = load_jsonl(PREPARED / "finqa_test.jsonl")
    if len(existing) > target:
        raise RuntimeError(f"现有 FinQA test 有 {len(existing)} 条，多于目标 {target}")
    if len(existing) == target:
        return existing
    used = {row["id"] for row in existing}
    pool = []
    for record in json.loads((RAW / "finqa_test.json").read_text(encoding="utf-8")):
        sample, reason = convert_finqa(record)
        if reason or sample["id"] in used:
            continue
        sample["split"] = "test"
        pool.append(sample)
    random.Random(42).shuffle(pool)
    extra = pool[: target - len(existing)]
    if len(existing) + len(extra) != target:
        raise RuntimeError("可自动判分的 FinQA 不足以补满测试集")
    return sorted(existing + extra, key=lambda sample: sample["id"])


def main() -> None:
    autos, mapping = auto_financebench()
    test_docs = {item["source"] for sample in autos for item in sample["evidence"]}
    dev_rows = text_dev(test_docs)
    finqa_target = CLEAN_TARGET - len(autos)
    finqa_rows = extend_finqa(finqa_target)
    write_jsonl(PREPARED / "financebench_test.jsonl", autos)
    write_jsonl(PREPARED / "financebench_dev.jsonl", dev_rows)
    write_jsonl(PREPARED / "finqa_test.jsonl", finqa_rows)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest.setdefault("financebench_mapping", {}).update(mapping)
    manifest["autograded_test"] = {
        "financebench_test": len(autos),
        "finqa_test": len(finqa_rows),
        "stress_test": 60,
        "total": len(autos) + len(finqa_rows) + 60,
        "reason": "FinanceBench 公开 150 条里只有单个数字答案的题能自动判分。这些题全部进入 test，不足 60 的部分用 FinQA test 补足，使 clean 与压力题合计 180。",
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("FinanceBench 自动判分", len(autos), "FinQA test", len(finqa_rows), "合计含压力题", len(autos) + len(finqa_rows) + 60)
    build_all()


if __name__ == "__main__":
    main()
