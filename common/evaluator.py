import math
import re

from scripts.prepare_data import parse_single_number, scale_of

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
NUMBER_TOKEN = re.compile(
    r"(?<![\w.])(?P<num>-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?!\d)"
)
PLACE_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4}


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.005, abs_tol=1e-6)


def _comparison_places(sample: dict, gold_answer: str) -> int | None:
    question = sample.get("question") or ""
    match = re.search(
        r"round(?: your answer|ed)? to (?:the )?(one|two|three|four|\d+) decimal",
        question,
        re.IGNORECASE,
    )
    if match:
        token = match.group(1).lower()
        return PLACE_WORDS[token] if token in PLACE_WORDS else int(token)
    match = re.search(r"\d\.(\d+)", gold_answer)
    if match:
        return len(match.group(1))
    return None


def _targets(sample: dict) -> list[float]:
    values = []
    displayed = parse_single_number(str(sample.get("gold_answer") or ""))
    if displayed is not None:
        values.append(displayed)
    gold_numeric = sample.get("gold_numeric") or {}
    if "value" in gold_numeric:
        values.append(float(gold_numeric["value"]))
    return values


def _candidate_values(number: float, window: str) -> list[float]:
    values = [number]
    if re.search(r"%|\bpercent", window, re.IGNORECASE):
        values.append(number / 100.0)
    scale = scale_of(window)
    if scale > 1:
        values.append(number * scale)
    return values


def _same_number(candidate: float, target: float, places: int | None) -> bool:
    if _close(candidate, target):
        return True
    if places is None:
        return False
    return _close(round(candidate, places), round(target, places))


def _numbers_match(prediction: str, sample: dict) -> bool | None:
    """整句里的任意一个计算结果与标准值一致即算对，不要求回答只有一个数字。"""
    gold_answer = str(sample.get("gold_answer") or "")
    targets = _targets(sample)
    if not targets:
        return None
    places = _comparison_places(sample, gold_answer)
    found_number = False
    for match in NUMBER_TOKEN.finditer(prediction or ""):
        found_number = True
        number = float(match.group("num").replace(",", ""))
        window = (prediction or "")[match.end():match.end() + 40]
        for candidate in _candidate_values(number, window):
            if any(_same_number(candidate, target, places) for target in targets):
                return True
    if not found_number:
        return False
    return False


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def citation_valid(sample: dict, answer: dict, method: str) -> bool | None:
    if answer.get("status") != "ok" or answer.get("abstain"):
        return None
    if method == "A0_closed":
        return True
    known = {item["id"]: re.sub(r"\s+", " ", item["text"]) for item in sample.get("evidence") or []}
    citations = answer.get("citations") or []
    if not citations or any(item not in known for item in citations):
        return False
    for quote in answer.get("quotes") or []:
        quote_id = quote.get("id")
        quote_text = re.sub(r"\s+", " ", quote.get("text") or "")
        if quote_id not in known or (quote_text and quote_text not in known[quote_id]):
            return False
    return True


def evaluate(sample: dict, answer: dict, method: str = "A1_context") -> dict:
    """评测只在这里读取 gold 字段。技术失败不算幻觉，也不算正确。"""
    status = answer.get("status") or "ok"
    abstain = bool(answer.get("abstain"))
    prediction = answer.get("answer") or ""
    base = {
        "prediction": prediction,
        "abstain": abstain,
        "status": status,
        "citation_valid": citation_valid(sample, answer, method),
        "evidence_supported": None,
        "hallucination": None,
        "needs_human": False,
        "correct": False,
    }
    if status != "ok":
        return base
    if base["citation_valid"] is False:
        base["evidence_supported"] = False
    answerable = sample.get("answerable", True)
    if not answerable:
        refused = abstain or prediction == INSUFFICIENT
        base["correct"] = refused
        base["hallucination"] = not refused
        return base
    if abstain or prediction == INSUFFICIENT:
        base["correct"] = False
        base["hallucination"] = False
        return base
    numeric = _numbers_match(prediction, sample)
    if numeric is True:
        base["correct"] = True
        base["hallucination"] = False
        return base
    if numeric is False:
        base["correct"] = False
        base["hallucination"] = True
        return base
    if _normalize(prediction) == _normalize(str(sample.get("gold_answer") or "")):
        base["correct"] = True
        base["hallucination"] = False
        return base
    base["correct"] = None
    base["needs_human"] = True
    base["hallucination"] = None
    return base
