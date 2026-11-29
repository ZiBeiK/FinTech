"""把 FinanceBench 与 FinQA 原始文件核对后写成统一 JSONL。

在项目根目录运行：python -m scripts.prepare_data

生成 clean 的 dev/test 后，继续写出压力集和缺证据集。
生成、审核和路由只能读取 id、question、context、evidence、question_type。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PREPARED = ROOT / "data" / "prepared"
SEED = 42

FB_DEV_N = 20
FB_TEST_N = 60
FQ_DEV_N = 20
FQ_TEST_N = 60
ARITH_OPS = {"add", "subtract", "multiply", "divide"}
NUMBER_RE = re.compile(
    r"\s*(?:approximately|about|around)?\s*"
    r"\(?\s*(?:usd|us\$|\$|€|£)?\s*"
    r"(-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?:%|percent)?\s*\)?\s*",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_stamp(path: Path) -> dict:
    stat = path.stat()
    return {
        "sha256": sha256_file(path),
        "bytes": stat.st_size,
        "file_mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def parse_single_number(answer: str) -> float | None:
    """答案整体就是一个数（可带货币符号、百分号、括号）时返回该数。"""
    match = NUMBER_RE.fullmatch(answer.strip().rstrip("."))
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.02, abs_tol=0.05)


def clean_number(value: float):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite gold number")
    rounded = round(value)
    if abs(value - rounded) < 1e-8:
        return int(rounded)
    return round(value, 8)


def match_mode(displayed: float, exe: float) -> str | None:
    if close(displayed, exe):
        return "same"
    if close(displayed / 100.0, exe):
        return "exe_is_ratio"
    if close(displayed * 100.0, exe):
        return "exe_is_percent_number"
    return None


def asks_basis_points(question: str) -> bool:
    return re.search(
        r"how many basis points|by how many basis points|in basis points|number of basis points",
        question,
        re.IGNORECASE,
    ) is not None


def asks_percentage_points(question: str) -> bool:
    return re.search(
        r"how many percentage points|in percentage points|percentage[- ]point",
        question,
        re.IGNORECASE,
    ) is not None


def asks_percent(question: str, answer: str) -> bool:
    if re.search(r"%|\bpercent\b", answer, re.IGNORECASE):
        return True
    return re.search(r"\b(percentage|percent)\b", question, re.IGNORECASE) is not None


def asks_ratio(question: str) -> bool:
    return re.search(
        r"\bratio\b|\btimes\b|\bmultiple\b|\broa\b|\broe\b|\broic\b|\bmargin\b|\byield\b|\bturnover\b",
        question,
        re.IGNORECASE,
    ) is not None


def asks_non_money_count(question: str) -> bool:
    if re.search(r"price|value|balance|cost|paid|pay|dollar|\$|\busd\b|how much", question, re.IGNORECASE):
        return False
    if re.search(r"square feet|\bindex\b", question, re.IGNORECASE):
        return True
    return re.search(r"how many|number of|headcount", question, re.IGNORECASE) is not None


def has_currency(text: str) -> bool:
    return re.search(r"\$|\busd\b|\bdollars?\b", text, re.IGNORECASE) is not None


def scale_of(text: str) -> int:
    if re.search(r"\bbillions?\b|\bbn\b", text, re.IGNORECASE):
        return 1_000_000_000
    if re.search(r"\bmillions?\b|\bmn\b", text, re.IGNORECASE):
        return 1_000_000
    if re.search(r"\bthousands?\b", text, re.IGNORECASE):
        return 1_000
    return 1


def answer_scale(question: str, evidence_text: str) -> int:
    """题面写了 in millions/billions/thousands 时，答案就处在这个数量级。

    人均、每股、每笔交易这类比值不再乘表格里的 billion/million，否则数量级会抵消后又被乘回去。
    """
    if re.search(r"\bper\b", question, re.IGNORECASE):
        return 1
    if scale_of(question) > 1 and re.search(r"\bin\b", question, re.IGNORECASE):
        return scale_of(question)
    if re.search(
        r"\b(?:amounts?\s+)?in\s+(?:usd\s+|us\$\s*)?(?:millions?|billions?|thousands?)\b"
        r"|\$\s*[\d,.]+\s*(?:million|billion|thousand)",
        evidence_text,
        re.IGNORECASE,
    ):
        return scale_of(evidence_text)
    return 1


def absolute_amount(number: float, scale: int) -> float:
    """number 是题面所写的数量级下的数字，例如 in millions 时的 6.6。"""
    return number * scale


def count_steps(program: str) -> int:
    return len(re.findall(r"(?:add|subtract|multiply|divide)\(", program))


def program_operators(program: str) -> list[str]:
    return re.findall(r"[A-Za-z_]+(?=\()", program or "")


def map_financebench_type(answer: str, reasoning: str | None) -> str:
    if parse_single_number(answer) is None:
        return "text"
    if reasoning and "numerical reasoning" in reasoning.lower():
        return "numerical"
    return "lookup"


def financebench_gold_numeric(question: str, answer: str) -> dict | None:
    number = parse_single_number(answer)
    if number is None:
        return None
    if asks_basis_points(question):
        return {"value": clean_number(number), "unit": "basis_point"}
    if asks_percentage_points(question):
        return {"value": clean_number(number), "unit": "percentage_point"}
    if asks_percent(question, answer):
        return {"value": clean_number(number / 100.0), "unit": "ratio"}
    if asks_ratio(question) and not has_currency(answer):
        return {"value": clean_number(number), "unit": "ratio"}
    text = f"{question}\n{answer}"
    if has_currency(text):
        return {
            "value": clean_number(absolute_amount(number, scale_of(text))),
            "unit": "USD",
        }
    return None


def make_context(evidence: list[dict]) -> str:
    return "\n".join(f"[{item['id']}] {item['text']}" for item in evidence)


def convert_financebench(record: dict) -> tuple[dict | None, str | None]:
    required = ("financebench_id", "question", "answer", "doc_name", "company", "evidence")
    for key in required:
        if key not in record or record[key] in (None, ""):
            return None, f"missing_{key}"
    if not isinstance(record["evidence"], list) or not record["evidence"]:
        return None, "missing_evidence"
    evidence = []
    for index, item in enumerate(record["evidence"]):
        if not isinstance(item, dict):
            return None, "evidence_not_object"
        text = item.get("evidence_text")
        if not isinstance(text, str) or not text.strip():
            return None, "empty_evidence_text"
        if "evidence_page_num" not in item:
            return None, "missing_evidence_page"
        page = item["evidence_page_num"]
        if not isinstance(page, int):
            return None, "evidence_page_not_int"
        source = item.get("doc_name") or record["doc_name"]
        if not source:
            return None, "missing_evidence_source"
        evidence.append({
            "id": f"e{index}",
            "text": text.strip(),
            "source": source,
            "page": page,
        })
    sample_id = str(record["financebench_id"])
    answer = str(record["answer"]).strip()
    question = str(record["question"]).strip()
    if not question or not answer:
        return None, "empty_question_or_answer"
    sample = {
        "id": sample_id,
        "parent_id": sample_id,
        "dataset": "financebench",
        "split": None,
        "question": question,
        "context": make_context(evidence),
        "evidence": evidence,
        "question_type": map_financebench_type(answer, record.get("question_reasoning")),
        "gold_answer": answer,
        "gold_numeric": financebench_gold_numeric(question, answer),
        "gold_program": None,
        "steps": None,
        "answerable": True,
        "condition": "clean",
    }
    return sample, None


def gold_key(key: str) -> tuple:
    match = re.fullmatch(r"(text|table)_(\d+)", key)
    if not match:
        return (2, 0, key)
    return (0 if match.group(1) == "text" else 1, int(match.group(2)), key)


def table_header(table) -> list[str]:
    if not isinstance(table, list) or not table or not isinstance(table[0], list):
        return []
    return [str(cell).strip() for cell in table[0] if str(cell).strip()]


def enrich_table_evidence(text: str, header: list[str], filename: str) -> str:
    parts = [text.strip()]
    missing = [cell for cell in header if cell.casefold() not in text.casefold()]
    if missing:
        parts.append("Table columns: " + " | ".join(header))
    header_text = " | ".join(header)
    unit_match = re.search(
        r"\([^)]*(?:million|billion|thousand|percent|%)[^)]*\)",
        header_text,
        re.IGNORECASE,
    )
    if unit_match and unit_match.group(0).casefold() not in text.casefold():
        parts.append("Unit note: " + unit_match.group(0))
    if filename and filename not in text:
        parts.append("Table source: " + filename)
    return "\n".join(parts)


def finqa_gold_numeric(question: str, answer: str, exe: float, evidence_text: str) -> dict | None:
    displayed = parse_single_number(answer)
    if displayed is None or not math.isfinite(exe):
        return None
    mode = match_mode(displayed, exe)
    if mode is None:
        return None
    if asks_basis_points(question):
        if mode != "same":
            return None
        return {"value": clean_number(displayed), "unit": "basis_point"}
    if asks_percentage_points(question):
        if mode != "same":
            return None
        return {"value": clean_number(displayed), "unit": "percentage_point"}
    if asks_percent(question, answer):
        if mode == "exe_is_percent_number":
            return None
        return {"value": clean_number(displayed / 100.0), "unit": "ratio"}
    if mode != "same":
        return None
    if asks_ratio(question) and not has_currency(answer):
        return {"value": clean_number(displayed), "unit": "ratio"}
    if asks_non_money_count(question):
        return {"value": clean_number(displayed), "unit": "number"}
    if re.search(r"share price|price per share", question, re.IGNORECASE):
        return {"value": clean_number(displayed), "unit": "USD"}
    scale = answer_scale(question, evidence_text)
    money_text = f"{question}\n{answer}\n{evidence_text}"
    if scale > 1 or has_currency(money_text):
        return {
            "value": clean_number(absolute_amount(displayed, scale)),
            "unit": "USD",
        }
    return {"value": clean_number(displayed), "unit": "number"}


def convert_finqa(record: dict) -> tuple[dict | None, str | None]:
    sample_id = record.get("id")
    qa = record.get("qa")
    if not sample_id:
        return None, "missing_id"
    if not isinstance(qa, dict):
        return None, "missing_qa"
    for key in ("question", "answer", "exe_ans", "program", "gold_inds"):
        if key not in qa or qa[key] in (None, ""):
            return None, f"missing_{key}"
    program = str(qa["program"]).strip()
    operators = program_operators(program)
    if not operators:
        return None, "no_operator"
    if any(op not in ARITH_OPS for op in operators):
        return None, "special_operator"
    if count_steps(program) < 1:
        return None, "no_arithmetic_operator"
    exe = qa["exe_ans"]
    if isinstance(exe, bool) or not isinstance(exe, (int, float)) or not math.isfinite(float(exe)):
        return None, "non_numeric_exe_ans"
    gold = qa["gold_inds"]
    if not isinstance(gold, dict) or not gold:
        return None, "empty_gold_evidence"
    filename = str(record.get("filename") or "")
    page_match = re.search(r"page_(\d+)", filename, re.IGNORECASE)
    page = int(page_match.group(1)) if page_match else None
    header = table_header(record.get("table"))
    evidence = []
    for key in sorted(gold, key=gold_key):
        raw_text = gold[key]
        if not isinstance(raw_text, str) or not raw_text.strip():
            return None, "empty_gold_evidence"
        text = raw_text.strip()
        if key.startswith("table_"):
            text = enrich_table_evidence(text, header, filename)
        evidence.append({
            "id": f"e{len(evidence)}",
            "text": text,
            "source": filename,
            "page": page,
        })
    question = str(qa["question"]).strip()
    answer = str(qa["answer"]).strip()
    if parse_single_number(answer) is None:
        return None, "answer_not_single_number"
    evidence_text = "\n".join(item["text"] for item in evidence)
    gold_numeric = finqa_gold_numeric(question, answer, float(exe), evidence_text)
    if gold_numeric is None:
        mode = match_mode(parse_single_number(answer), float(exe))
        if mode is None:
            return None, "answer_exe_mismatch"
        return None, "unit_ambiguous"
    sample = {
        "id": str(sample_id),
        "parent_id": str(sample_id),
        "dataset": "finqa",
        "split": None,
        "question": question,
        "context": make_context(evidence),
        "evidence": evidence,
        "question_type": "numerical",
        "gold_answer": answer,
        "gold_numeric": gold_numeric,
        "gold_program": program,
        "steps": count_steps(program),
        "answerable": True,
        "condition": "clean",
    }
    return sample, None


def sample_financebench(samples: list[dict], groups: dict[str, list[dict]], rng: random.Random):
    """整份文档只进入一个 split。名额凑不满时，只拆开一份文档，余下题目不进入另一个 split。"""
    names = sorted(groups)
    rng.shuffle(names)

    def take_whole(pool: list[str], limit: int) -> tuple[list[dict], list[str], list[dict]]:
        chosen, pending = [], []
        count = 0
        for name in pool:
            items = groups[name]
            if count + len(items) <= limit:
                chosen.extend(items)
                count += len(items)
            else:
                pending.append(name)
        held = []
        if count < limit and pending:
            need = limit - count
            pending.sort(key=lambda name: (len(groups[name]) < need, len(groups[name]), name))
            donor = next((name for name in pending if len(groups[name]) >= need), None)
            if donor is None:
                donor = max(pending, key=lambda name: (len(groups[name]), name))
            items = groups[donor]
            chosen.extend(items[:need])
            held = items[need:]
            pending = [name for name in pending if name != donor]
            count = len(chosen)
        return chosen, pending, held

    dev, remaining, dev_held = take_whole(names, FB_DEV_N)
    test, leftover, test_held = take_whole(remaining, FB_TEST_N)
    not_selected = [*dev_held, *test_held]
    for name in leftover:
        not_selected.extend(groups[name])
    return dev, test, not_selected


def step_bucket(steps: int) -> str:
    if steps <= 1:
        return "1"
    if steps == 2:
        return "2"
    return "3+"


def allocate_buckets(total: int, available: dict[str, int]) -> dict[str, int]:
    targets = {
        "1": total * 2 // 5,
        "2": total * 2 // 5,
        "3+": total - (total * 2 // 5) * 2,
    }
    assigned = {}
    shortfall = 0
    for key, want in targets.items():
        take = min(want, available[key])
        assigned[key] = take
        shortfall += want - take
    for key in ("3+", "2", "1"):
        spare = available[key] - assigned[key]
        give = min(spare, shortfall)
        assigned[key] += give
        shortfall -= give
    if shortfall:
        raise RuntimeError(f"FinQA 可用样本不足，还差 {shortfall} 条")
    return assigned


def sample_finqa(samples: list[dict], total: int, rng: random.Random) -> list[dict]:
    buckets = {"1": [], "2": [], "3+": []}
    for sample in sorted(samples, key=lambda item: item["id"]):
        buckets[step_bucket(sample["steps"])].append(sample)
    targets = allocate_buckets(total, {key: len(value) for key, value in buckets.items()})
    chosen = []
    for key in ("1", "2", "3+"):
        pool = buckets[key][:]
        rng.shuffle(pool)
        chosen.extend(pool[: targets[key]])
    chosen.sort(key=lambda item: item["id"])
    return chosen


def sources_of(samples: list[dict]) -> set[str]:
    found = set()
    for sample in samples:
        for item in sample["evidence"]:
            found.add(item["source"])
    return found


def summarize(samples: list[dict]) -> dict:
    return {
        "n": len(samples),
        "ids": [sample["id"] for sample in samples],
        "question_type": dict(Counter(sample["question_type"] for sample in samples)),
        "gold_numeric_unit": dict(Counter(
            (sample["gold_numeric"] or {}).get("unit", "null") for sample in samples
        )),
        "steps": dict(Counter(
            sample["steps"] if sample["steps"] is not None else "null" for sample in samples
        )),
    }


def stamp_split(samples: list[dict], split: str) -> list[dict]:
    stamped = []
    for sample in sorted(samples, key=lambda item: item["id"]):
        row = dict(sample)
        row["split"] = split
        stamped.append(row)
    return stamped


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"{path.name}:{line_no} 是空行")
        rows.append(json.loads(line))
    return rows


def self_check() -> None:
    assert parse_single_number("$1577.00") == 1577
    assert parse_single_number("65.4%") == 65.4
    assert parse_single_number("no") is None
    assert financebench_gold_numeric(
        "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
        "$1577.00",
    ) == {"value": 1_577_000_000, "unit": "USD"}
    assert financebench_gold_numeric(
        "What is the year-over-year change (in units of percents)?",
        "65.4%",
    ) == {"value": 0.654, "unit": "ratio"}
    assert financebench_gold_numeric(
        "What is the fixed asset turnover ratio?",
        "24.26",
    ) == {"value": 24.26, "unit": "ratio"}
    assert finqa_gold_numeric("what percentage returned?", "93.5%", 0.935, "")["unit"] == "ratio"
    assert finqa_gold_numeric("what percentage returned?", "93.5%", 0.935, "")["value"] == 0.935
    assert finqa_gold_numeric("what percentage comes from canada?", "24.69%", 24.69136, "")["value"] == 0.2469
    assert finqa_gold_numeric("what percentage?", "25%", 0.19495, "") is None
    assert finqa_gold_numeric(
        "in millions , what was the change in the estimated sensitivity to a one basis point increase?",
        "10",
        10,
        "a gain of $ 35 million and $ 25 million",
    ) == {"value": 10_000_000, "unit": "USD"}
    assert finqa_gold_numeric(
        "by how many basis points did net interest yield improve?",
        "11",
        11,
        "",
    ) == {"value": 11, "unit": "basis_point"}
    assert financebench_gold_numeric("What is the FY2017 return on assets (ROA)?", "0.01") == {
        "value": 0.01,
        "unit": "ratio",
    }
    assert clean_number(643822.41) == 643822.41
    assert finqa_gold_numeric(
        "what is the average payment volume per transaction for visa inc?",
        "44.9",
        44.9,
        "payments volume ( in billions ) is $ 100",
    ) == {"value": 44.9, "unit": "USD"}
    assert finqa_gold_numeric(
        "purchase commitments ( in thousands ) totaled what?",
        "12893",
        12893,
        "",
    ) == {"value": 12_893_000, "unit": "USD"}
    assert finqa_gold_numeric(
        "what is the difference between total sales and total payments received during 2013?",
        "29.6",
        29.6,
        "( amounts in millions ) the trade receivable of 2013 is $ 546.5",
    )["value"] == 29_600_000
    assert count_steps("subtract(5829, 5735), divide(#0, 5735)") == 2
    assert program_operators("table_average(settlements, none)") == ["table_average"]


def main() -> None:
    self_check()
    fb_path = RAW / "financebench.jsonl"
    dev_path = RAW / "finqa_dev.json"
    test_path = RAW / "finqa_test.json"
    for path in (fb_path, dev_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少原始文件 {path}")

    fb_raw = load_jsonl(fb_path)
    finqa_dev_raw = json.loads(dev_path.read_text(encoding="utf-8"))
    finqa_test_raw = json.loads(test_path.read_text(encoding="utf-8"))
    if not isinstance(finqa_dev_raw, list) or not isinstance(finqa_test_raw, list):
        raise ValueError("FinQA 原始文件不是 JSON 数组")

    fb_samples = []
    fb_excluded = []
    fb_meta = {}
    groups = defaultdict(list)
    for record in fb_raw:
        sample, reason = convert_financebench(record)
        if reason:
            fb_excluded.append({
                "id": record.get("financebench_id"),
                "reason": reason,
            })
            continue
        fb_samples.append(sample)
        groups[record["doc_name"]].append(sample)
        fb_meta[sample["id"]] = {
            "doc_name": record["doc_name"],
            "company": record["company"],
            "original_question_type": record.get("question_type"),
            "question_reasoning": record.get("question_reasoning"),
            "mapped_question_type": sample["question_type"],
        }
    for items in groups.values():
        items.sort(key=lambda sample: sample["id"])

    official_dev_files = {item.get("filename") for item in finqa_dev_raw}
    official_test_files = {item.get("filename") for item in finqa_test_raw}
    filename_overlap = sorted(official_dev_files & official_test_files)

    def convert_split(records: list[dict], official_split: str):
        kept, excluded = [], []
        for record in records:
            sample, reason = convert_finqa(record)
            if reason:
                excluded.append({"id": record.get("id"), "split": official_split, "reason": reason})
                continue
            kept.append(sample)
        return kept, excluded

    fq_dev_eligible, fq_dev_excluded = convert_split(finqa_dev_raw, "dev")
    fq_test_eligible, fq_test_excluded = convert_split(finqa_test_raw, "test")

    fb_dev, fb_test, fb_held = sample_financebench(fb_samples, groups, random.Random(SEED))
    fq_dev = sample_finqa(fq_dev_eligible, FQ_DEV_N, random.Random(SEED))
    fq_test = sample_finqa(fq_test_eligible, FQ_TEST_N, random.Random(SEED))
    fq_dev_ids = {sample["id"] for sample in fq_dev}
    fq_test_ids = {sample["id"] for sample in fq_test}

    fb_dev = stamp_split(fb_dev, "dev")
    fb_test = stamp_split(fb_test, "test")
    fq_dev = stamp_split(fq_dev, "dev")
    fq_test = stamp_split(fq_test, "test")

    if sources_of(fb_dev) & sources_of(fb_test):
        raise RuntimeError("FinanceBench 同一文档同时进入了 dev 和 test")
    if sources_of(fq_dev) & sources_of(fq_test):
        raise RuntimeError("FinQA 同一来源文档同时进入了 dev 和 test")
    if len(fb_dev) != FB_DEV_N or len(fb_test) != FB_TEST_N:
        raise RuntimeError(f"FinanceBench 抽样数量为 {len(fb_dev)}/{len(fb_test)}，不是 {FB_DEV_N}/{FB_TEST_N}")
    if len(fq_dev) != FQ_DEV_N or len(fq_test) != FQ_TEST_N:
        raise RuntimeError(f"FinQA 抽样数量为 {len(fq_dev)}/{len(fq_test)}，不是 {FQ_DEV_N}/{FQ_TEST_N}")

    same_page = 0
    evidence_count = 0
    for record in fb_raw:
        for item in record["evidence"]:
            evidence_count += 1
            if item.get("evidence_text") == item.get("evidence_text_full_page"):
                same_page += 1

    write_jsonl(PREPARED / "financebench_dev.jsonl", fb_dev)
    write_jsonl(PREPARED / "financebench_test.jsonl", fb_test)
    write_jsonl(PREPARED / "finqa_dev.jsonl", fq_dev)
    write_jsonl(PREPARED / "finqa_test.jsonl", fq_test)
    preview = fb_dev[:5] + fq_dev[:5]
    write_jsonl(PREPARED / "shared_dev_preview_10.jsonl", preview)

    manifest = {
        "verified_on": "2026-11-29",
        "seed": SEED,
        "license_notes": {
            "financebench": "FinanceBench 数据集卡为 CC BY-NC 4.0，仅用于课程研究，报告需保留 Patronus AI / Islam et al. 的归属。",
            "finqa": "FinQA 按原仓库许可使用，报告需引用 Chen et al. 2021。",
        },
        "sources": {
            "financebench.jsonl": {
                **file_stamp(fb_path),
                "n_records": len(fb_raw),
                "fields": sorted(fb_raw[0].keys()),
                "evidence_fields": sorted(fb_raw[0]["evidence"][0].keys()),
                "duplicate_ids": len(fb_raw) - len({row["financebench_id"] for row in fb_raw}),
                "empty_required_fields": len(fb_excluded),
                "evidence_text_equals_full_page": f"{same_page}/{evidence_count}",
                "domain_question_num_null": sum(row.get("domain_question_num") is None for row in fb_raw),
                "question_reasoning_null": sum(row.get("question_reasoning") is None for row in fb_raw),
            },
            "finqa_dev.json": {
                **file_stamp(dev_path),
                "n_records": len(finqa_dev_raw),
                "fields": sorted(finqa_dev_raw[0].keys()),
                "qa_fields": sorted(finqa_dev_raw[0]["qa"].keys()),
                "official_filename_overlap_with_test": filename_overlap,
            },
            "finqa_test.json": {
                **file_stamp(test_path),
                "n_records": len(finqa_test_raw),
                "fields": sorted(finqa_test_raw[0].keys()),
                "qa_fields": sorted(finqa_test_raw[0]["qa"].keys()),
            },
        },
        "rules": {
            "sampling": "按 ID 排序后，用 random.Random(42) 抽样。FinanceBench 与 FinQA 各自独立使用种子 42。",
            "financebench_grouping": "先按 doc_name 整组分配。dev 目标 20、test 目标 60。只有在整组放不下时才拆开一份文档，该文档剩余题目不进入另一个 split。",
            "financebench_question_type": "答案整体是单个数字时：原始 question_reasoning 含 Numerical reasoning 记为 numerical，否则记为 lookup。其余记为 text。",
            "financebench_gold_numeric": "只有答案是单个数字且单位能从题面或答案确定时才填写。题面要求 basis points 时 unit 为 basis_point；要求 percentage point 时 unit 为 percentage_point。百分数写成 ratio（65.4% → 0.654）。题面含 ratio、ROA、margin、yield、turnover 且答案不是金额时，按印刷值记为 ratio。带美元且写明 million/billion/thousand 时换算成绝对 USD。只是提到 basis point、但问的是金额时，不标成点数。口径不明则为 null。",
            "financebench_context": "context 只拼接 evidence_text，不放入 justification、answer 或 question_reasoning。",
            "finqa_filter": "只保留程序运算符全部属于 add/subtract/multiply/divide、exe_ans 为有限数字、gold_inds 非空、答案是单个数字，且该数字与 exe_ans 在相对误差 0.02 或绝对误差 0.05 内一致的题。表格聚合、比较运算和无法对齐的百分比一律排除。",
            "finqa_unit": "单位只根据题面和答案判断，不因为证据里偶然出现 % 或 basis point 就改单位。百分数写成 ratio。题面明确问 basis points 时 unit 为 basis_point，问 percentage point 时 unit 为 percentage_point。题面问 ratio 时保留印刷值。题面写明 in thousands/millions/billions 时，按该数量级换算成绝对 USD。证据里的 $108 million 或 ( in millions ) 同样换算，但题面含 per（每股、每笔）时不再乘表格数量级。股数、人数、门店数、平方英尺和指数保留印刷值，unit 为 number。",
            "finqa_context": "证据只来自 gold_inds。table_* 片段若缺表头或单位，补入表头、单位说明和文件名。不把 program、answer、exe_ans 写入 context。",
            "finqa_steps": "steps 等于 add(、subtract(、multiply(、divide( 的出现次数。抽样按 1 步、2 步、3 步及以上约 40%/40%/20% 分配。",
            "finqa_split": "dev 只从官方 dev.json 抽取，test 只从官方 test.json 抽取。官方文件名没有跨集合重复。",
            "leakage": "gold_answer、gold_numeric、gold_program、steps、answerable、condition、parent_id 只供评测，不能进入生成 Prompt。",
        },
        "exclusions": {
            "financebench": dict(Counter(item["reason"] for item in fb_excluded)),
            "finqa_dev": dict(Counter(item["reason"] for item in fq_dev_excluded)),
            "finqa_test": dict(Counter(item["reason"] for item in fq_test_excluded)),
            "financebench_records": fb_excluded,
            "finqa_records": fq_dev_excluded + fq_test_excluded,
        },
        "splits": {
            "financebench_dev": summarize(fb_dev),
            "financebench_test": summarize(fb_test),
            "finqa_dev": summarize(fq_dev),
            "finqa_test": summarize(fq_test),
        },
        "not_selected": {
            "financebench_ids": [sample["id"] for sample in sorted(fb_held, key=lambda item: item["id"])],
            "finqa_dev_ids": [sample["id"] for sample in fq_dev_eligible if sample["id"] not in fq_dev_ids],
            "finqa_test_ids": [sample["id"] for sample in fq_test_eligible if sample["id"] not in fq_test_ids],
        },
        "financebench_mapping": {
            sample_id: fb_meta[sample_id]
            for sample_id in [sample["id"] for sample in fb_dev + fb_test]
        },
        "eligible_before_sampling": {
            "financebench": len(fb_samples),
            "finqa_dev": len(fq_dev_eligible),
            "finqa_test": len(fq_test_eligible),
        },
        "preview_ids": [sample["id"] for sample in preview],
    }
    manifest_path = ROOT / "data" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("FinanceBench 原始", len(fb_raw), "保留", len(fb_samples), "排除", len(fb_excluded))
    print("  dev/test", len(fb_dev), len(fb_test), "文档交集", len(sources_of(fb_dev) & sources_of(fb_test)))
    print("  题型", summarize(fb_dev)["question_type"], summarize(fb_test)["question_type"])
    print("  单位", summarize(fb_dev)["gold_numeric_unit"], summarize(fb_test)["gold_numeric_unit"])
    print("FinQA 官方 dev/test", len(finqa_dev_raw), len(finqa_test_raw), "文件名交集", len(filename_overlap))
    print("  可用", len(fq_dev_eligible), len(fq_test_eligible))
    print("  排除", dict(Counter(item["reason"] for item in fq_dev_excluded)), dict(Counter(item["reason"] for item in fq_test_excluded)))
    print("  抽中 dev/test", len(fq_dev), len(fq_test))
    print("  步数", summarize(fq_dev)["steps"], summarize(fq_test)["steps"])
    print("  单位", summarize(fq_dev)["gold_numeric_unit"], summarize(fq_test)["gold_numeric_unit"])
    print("预览 10 条", manifest["preview_ids"])
    print("写出", manifest_path)
    from scripts.build_stress import build_all
    build_all()


if __name__ == "__main__":
    main()
