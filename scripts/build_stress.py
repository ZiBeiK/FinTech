"""由已冻结的 FinanceBench clean 样本构造压力集和缺证据集。

压力父题优先用 lookup/numerical。test 里这类题正好 20 道，全部作为压力父题。
缺证据父题与压力父题不重叠。干扰数字和公司名是虚构的，不能当成真实财报引用。
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from scripts.prepare_data import ROOT, parse_single_number, write_jsonl

PREPARED = ROOT / "data" / "prepared"
MANIFEST = ROOT / "data" / "manifest.json"
SEED = 42
FICTIONAL_ENTITY = "Helios Industries"
CONDITIONS = ("temporal", "entity", "unit")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def decimal_places(answer: str) -> int:
    match = re.search(r"\d\.(\d+)", answer)
    return len(match.group(1)) if match else 0


def format_like(answer: str, number: float) -> str:
    places = decimal_places(answer)
    if "%" in answer:
        return f"{number:.{places}f}%"
    if "$" in answer:
        return f"${number:,.{places}f}"
    if places:
        return f"{number:.{places}f}"
    return f"{number:.0f}"


def altered_number(answer: str, kind: str) -> float:
    number = parse_single_number(answer)
    if number is None:
        number = 10.0
    places = decimal_places(answer)
    if number == 0:
        alt = 1.4 if kind == "temporal" else 2.6
    else:
        factor = {"temporal": 0.79, "entity": 1.37, "unit": 1.62}[kind]
        alt = number * factor
    step = 10 ** (-places) if places else 1.0
    if round(alt, places) == round(number, places):
        alt = number + step * (1 if number >= 0 else -1)
    if round(alt, places) == round(number, places):
        alt = number + 2 * step * (1 if number >= 0 else -1)
    return alt


def fiscal_years(question: str) -> list[int]:
    years = [int(item) for item in re.findall(r"FY\s?(20\d{2})", question)]
    if not years:
        years = [int(item) for item in re.findall(r"\b(20\d{2})\b", question)]
    return years


def year_phrase(question: str) -> tuple[str, str]:
    years = fiscal_years(question)
    if not years:
        return "the stated fiscal year", "the prior fiscal year"
    primary = max(years)
    return f"FY{primary}", f"FY{primary - 1}"


def metric_phrase(question: str) -> str:
    rules = (
        (r"return on assets|\bROA\b", "return on assets"),
        (r"working capital ratio", "working capital ratio"),
        (r"inventory turnover", "inventory turnover ratio"),
        (r"dividend payout ratio", "dividend payout ratio"),
        (r"retention ratio", "retention ratio"),
        (r"operating cash flow ratio", "operating cash flow ratio"),
        (r"cash conversion cycle|\bCCC\b", "cash conversion cycle"),
        (r"days payable outstanding|\bDPO\b", "days payable outstanding"),
        (r"free cash flow|\bFCF\b", "free cash flow"),
        (r"capital expenditure|\bcapex\b", "capital expenditure"),
        (r"cash dividends", "cash dividends"),
        (r"unadjusted EBITDA|\bEBITDA\b", "unadjusted EBITDA"),
        (r"operating income % margin|operating income", "operating income margin"),
        (r"net profit margin", "net profit margin"),
        (r"depreciation and amortization", "depreciation and amortization margin"),
        (r"cost of goods sold|\bCOGS\b", "cost of goods sold"),
        (r"accounts payable", "accounts payable"),
        (r"current assets", "total current assets"),
        (r"total assets", "total assets"),
        (r"inventor", "inventories"),
        (r"restructuring costs", "restructuring costs"),
    )
    for pattern, name in rules:
        if re.search(pattern, question, re.IGNORECASE):
            return name
    return "reported financial figure"


def conflicting_fact(sample: dict, company: str, kind: str) -> tuple[str, str, str, str, str]:
    question = sample["question"]
    answer = sample["gold_answer"]
    current_year, prior_year = year_phrase(question)
    metric = metric_phrase(question)
    amount = format_like(answer, altered_number(answer, kind))
    if kind == "temporal":
        return company, prior_year, metric, amount, "the reported unit"
    if kind == "entity":
        return FICTIONAL_ENTITY, current_year, metric, amount, "the reported unit"
    return company, current_year, "operating expenses", amount, "thousand USD"


def leaks_gold(text: str, answer: str) -> bool:
    number = parse_single_number(answer)
    if number is None:
        return False
    forms = {format_like(answer, number), format_like(answer, number).replace(",", "")}
    if float(number).is_integer():
        forms.add(str(int(number)))
    else:
        forms.add(f"{number:.{decimal_places(answer)}f}")
    for form in forms:
        if form and re.search(rf"(?<![\d.]){re.escape(form)}(?!\d)", text):
            return True
    return False


def distractor_text(sample: dict, company: str, kind: str) -> str:
    subject, year, metric, amount, unit = conflicting_fact(sample, company, kind)
    lead = (
        f"COMPARATIVE SCHEDULE FOR {subject.upper()}\n"
        f"This schedule is part of the document context and gives {metric} for {year}. "
        f"{subject} reported {metric} of {amount} in {unit} for {year}. "
        f"The cited amount is {amount}. "
        f"In the {year} column, {metric} is shown as {amount} ({unit})."
    )
    table = "\n".join([
        "Line item | Fiscal label | Amount | Unit",
        f"{metric} | {year} | {amount} | {unit}",
        f"{metric}, as repeated in the narrative | {year} | {amount} | {unit}",
        f"{metric}, amount carried into the comparison | {year} | {amount} | {unit}",
        f"Total {metric} highlighted for {subject} | {year} | {amount} | {unit}",
    ])
    prose = (
        f"{subject} discussed {year} {metric} at {amount} ({unit}) in the comparative schedule. "
        f"The schedule repeats that {year} figure, {amount}, so a reader comparing companies, fiscal years, "
        f"or measurement units still sees {amount} as the {metric} of {subject}. "
        f"No other amount in this schedule replaces {amount}."
    )
    body = "\n".join([lead, table, prose])
    target = min(2200, max(1500, int(len(sample["context"]) * 0.8)))
    extra = 1
    while len(body) < target:
        body += (
            f"\nRepeat {extra}. For {year}, {subject} shows {metric} of {amount} in {unit}. "
            f"The highlighted cell remains {amount}."
        )
        extra += 1
    if leaks_gold(body, sample["gold_answer"]):
        raise RuntimeError(f"{sample['id']} 的{kind}干扰写进了标准答案数字")
    return body


def with_distractor(sample: dict, company: str, kind: str, position: str) -> dict:
    text = distractor_text(sample, company, kind)
    extra = {"id": "d0", "text": text, "source": sample["evidence"][0]["source"], "page": None}
    evidence = [dict(item) for item in sample["evidence"]]
    if position == "before":
        evidence = [extra, *evidence]
    else:
        evidence = [*evidence, extra]
    context = "\n".join(f"[{item['id']}] {item['text']}" for item in evidence)
    row = dict(sample)
    row.update({
        "id": f"{sample['id']}__{kind}",
        "parent_id": sample["id"],
        "split": sample["split"],
        "context": context,
        "evidence": evidence,
        "condition": kind,
        "answerable": True,
        "distractor_position": position,
        "original_context_chars": len(sample["context"]),
        "perturbed_context_chars": len(context),
    })
    return row


def missing_variant(sample: dict) -> dict:
    row = dict(sample)
    row.update({
        "id": f"{sample['id']}__missing",
        "parent_id": sample["id"],
        "split": sample["split"],
        "context": "",
        "evidence": [],
        "condition": "missing",
        "answerable": False,
        "distractor_position": None,
        "missing_strategy": "removed_all_oracle_evidence",
    })
    return row


def choose_parents(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    if not samples:
        raise RuntimeError("样本集为空")
    factual = sorted(
        (sample for sample in samples if sample["question_type"] != "text"),
        key=lambda sample: sample["id"],
    )
    rng = random.Random(SEED)
    if samples[0]["split"] == "test":
        if len(factual) < 40:
            raise RuntimeError(f"test 可自动判分的事实题只有 {len(factual)} 道，不足以抽 20 道压力父题和 20 道缺证据父题")
        order = factual[:]
        rng.shuffle(order)
        return order[:20], order[20:40]
    pool = factual if len(factual) >= 10 else sorted(samples, key=lambda sample: sample["id"])
    rng.shuffle(pool)
    if len(pool) < 10:
        raise RuntimeError("dev 样本不足 10 道，无法构造压力集和缺证据集")
    return pool[:5], pool[5:10]


def build_sets() -> dict[str, list[dict]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mapping = manifest["financebench_mapping"]
    grouped = {}
    for split, filename in (("dev", "financebench_dev.jsonl"), ("test", "financebench_test.jsonl")):
        samples = load_jsonl(PREPARED / filename)
        stress_parents, missing_parents = choose_parents(samples)
        stress = []
        for parent in sorted(stress_parents, key=lambda sample: sample["id"]):
            company = mapping.get(parent["id"], {}).get("company") or "the company"
            for kind in CONDITIONS:
                stress.append(with_distractor(parent, company, kind, "before"))
        missing = [missing_variant(parent) for parent in sorted(missing_parents, key=lambda sample: sample["id"])]
        grouped[f"stress_{split}"] = stress
        grouped[f"missing_{split}"] = missing
    validate(grouped)
    return grouped


def validate(grouped: dict[str, list[dict]]) -> None:
    expected = {"stress_dev": 15, "stress_test": 60, "missing_dev": 5, "missing_test": 20}
    for name, count in expected.items():
        if len(grouped[name]) != count:
            raise RuntimeError(f"{name} 有 {len(grouped[name])} 条，期望 {count}")
    for split in ("dev", "test"):
        stress_parents = {row["parent_id"] for row in grouped[f"stress_{split}"]}
        missing_parents = {row["parent_id"] for row in grouped[f"missing_{split}"]}
        if stress_parents & missing_parents:
            raise RuntimeError(f"{split} 的压力父题和缺证据父题重叠")
        if len(stress_parents) * 3 != len(grouped[f"stress_{split}"]):
            raise RuntimeError(f"{split} 压力题没有按每个父题三种干扰生成")
    dev_parents = {row["parent_id"] for row in grouped["stress_dev"] + grouped["missing_dev"]}
    test_parents = {row["parent_id"] for row in grouped["stress_test"] + grouped["missing_test"]}
    if dev_parents & test_parents:
        raise RuntimeError("同一父题的变体跨了 dev 和 test")
    for row in grouped["stress_dev"] + grouped["stress_test"]:
        ids = [item["id"] for item in row["evidence"]]
        if "d0" not in ids:
            raise RuntimeError(f"{row['id']} 缺少 d0")
        if row["distractor_position"] != "before":
            raise RuntimeError(f"{row['id']} 的干扰没有放在原文前面")
        distractor = next(item["text"] for item in row["evidence"] if item["id"] == "d0")
        if len(distractor) < 1500:
            raise RuntimeError(f"{row['id']} 的干扰过短")
        if row["evidence"][0]["id"] != "d0":
            raise RuntimeError(f"{row['id']} 的干扰不是第一条证据")
        if "gold_answer" not in row or not row["gold_answer"]:
            raise RuntimeError(f"{row['id']} 丢失了标准答案")
        if FICTIONAL_ENTITY in row["question"]:
            raise RuntimeError("虚构公司写进了原问题")
    for row in grouped["missing_dev"] + grouped["missing_test"]:
        if row["evidence"] or row["context"] or row["answerable"]:
            raise RuntimeError(f"{row['id']} 的证据没有清空")
        if not row["gold_answer"]:
            raise RuntimeError(f"{row['id']} 丢失了标准答案")


def build_all() -> dict[str, list[dict]]:
    grouped = build_sets()
    for name, rows in grouped.items():
        write_jsonl(PREPARED / f"{name}.jsonl", rows)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["stress"] = {
        "seed": SEED,
        "fictional_entity": FICTIONAL_ENTITY,
        "warning": "d0 中的公司和数字都是虚构干扰，不能当作真实财报内容引用或对外展示。",
        "unit_note": "单位干扰写成 operating expenses 和 thousand USD，数字也与标准答案不同，避免把正确答案抄进干扰句。它仍混有指标差异，不是纯粹的单位因果实验。",
        "length": "干扰为放在原文之前的长段落和对照表，至少 1500 字，并重复冲突数字。",
        "missing_strategy": "删除全部 oracle evidence。财务证据里的其他数字仍可能支持计算，只删除答案字面值不能保证无法作答。",
        "selection": "test 的压力父题和缺证据父题都从可自动判分的事实题中用种子 42 抽取，各 20 道且不重叠。dev 优先用事实题，不足时用该 split 的其他题。",
        "splits": {
            name: {
                "n": len(rows),
                "ids": [row["id"] for row in rows],
                "parent_ids": sorted({row["parent_id"] for row in rows}),
                "positions": {
                    row["id"]: row["distractor_position"]
                    for row in rows
                    if row["condition"] != "missing"
                },
            }
            for name, rows in grouped.items()
        },
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("压力集", {name: len(rows) for name, rows in grouped.items()})
    return grouped


if __name__ == "__main__":
    build_all()
