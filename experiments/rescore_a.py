"""用当前评测规则重判已保存的预测，不重新调用模型。"""

import json
from pathlib import Path

from common.evaluator import evaluate
from common.io_utils import ROOT, load_jsonl

PREPARED = ROOT / "data" / "prepared"
RESULTS = ROOT / "results" / "A"


def load_gold() -> dict[str, dict]:
    gold = {}
    for name in (
        "financebench_dev.jsonl",
        "financebench_test.jsonl",
        "finqa_dev.jsonl",
        "finqa_test.jsonl",
        "stress_dev.jsonl",
        "stress_test.jsonl",
        "missing_dev.jsonl",
        "missing_test.jsonl",
    ):
        path = PREPARED / name
        if path.exists():
            for row in load_jsonl(path):
                gold[row["id"]] = row
    return gold


def rescore_file(path: Path, gold: dict[str, dict]) -> tuple[int, int]:
    rows = load_jsonl(path)
    before = sum(row.get("correct") is True for row in rows)
    for row in rows:
        sample = gold[row["id"]]
        judged = evaluate(
            sample,
            {
                "answer": row.get("prediction") or "",
                "abstain": row.get("abstain"),
                "status": row.get("status") or "ok",
                "citations": ["e0"] if row.get("citation_valid") else [],
                "quotes": [],
            },
        )
        row["correct"] = judged["correct"]
        row["hallucination"] = judged["hallucination"]
        row["needs_human"] = judged["needs_human"]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    after = sum(row.get("correct") is True for row in rows)
    return before, after


def main():
    gold = load_gold()
    for name in ("A1_context.jsonl", "stress.jsonl"):
        path = RESULTS / name
        if not path.exists():
            continue
        before, after = rescore_file(path, gold)
        print(f"{name}: 原来答对 {before}，重判后答对 {after}")


if __name__ == "__main__":
    main()
