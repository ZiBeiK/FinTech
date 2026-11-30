"""Deterministic correctness for an unambiguous, single-quantity financial answer."""

import math
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import NamedTuple

from scripts.prepare_data import scale_of


NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
CURRENCY = r"US\$|USD|\$|EUR|€|GBP|£|CAD|C\$|AUD|A\$|JPY|¥|CNY|RMB"
SCALE = r"thousands?|millions?|billions?|bn|mn|[kmb]"
UNIT = (
    r"%|percent(?:age)?[- ]points?|p\.?p\.?|basis[- ]points?|bps?|percent(?:s)?|per cent|"
    r"days?|ratio|times|[x×]|(?:US\s+)?dollars?|euros?|pounds?|"
    + CURRENCY
)
QUANTITY = re.compile(
    rf"(?P<sign1>[+-]?)\s*(?P<currency>{CURRENCY})?\s*(?P<sign2>[+-]?)\s*"
    rf"(?P<number>{NUMBER})\s*(?P<scale>{SCALE})?\s*(?P<unit>{UNIT})?",
    re.IGNORECASE,
)
REQUESTED_SCALE = re.compile(
    r"\bin\s+(?:(?:USD|US\s+dollars?|dollars?)\s+)?(thousands?|millions?|billions?)\b",
    re.IGNORECASE,
)
PLACES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
ROUNDING = re.compile(
    r"\bround(?:ed)?(?:\s+(?:(?:the|your)\s+)?(?:answer|result))?\s+to\s+(?:the\s+)?"
    r"(?:(?P<places>" + "|".join(PLACES) + r"|\d{1,2})\s+decimal\b|(?:nearest\s+)?(?:whole number|integer)\b)",
    re.IGNORECASE,
)


class Quantity(NamedTuple):
    number: Decimal
    unit: str
    scale: int


def _parse(text: str) -> Quantity | None:
    text = str(text).strip().removesuffix(".").strip().lower().replace("−", "-")
    parentheses = text.startswith("(") and text.endswith(")")
    match = QUANTITY.fullmatch(text[1:-1].strip() if parentheses else text)
    if not match:
        return None
    signs = match["sign1"] + match["sign2"]
    if len(signs) > 1 or (parentheses and signs):
        return None
    number = Decimal(match["number"].replace(",", ""))
    if signs == "-" or parentheses:
        number = -number
    scale_text = match["scale"] or ""
    scale = {"k": 1000, "m": 10**6, "b": 10**9}.get(scale_text, scale_of(scale_text))
    unit = match["unit"] or ""
    prefix = match["currency"] or ""
    if prefix and unit:  # A mixed or duplicated unit needs interpretation.
        return None
    label = (prefix or unit).replace(".", "")
    if label in ("usd", "dollar", "dollars", "us dollar", "us dollars", "us$"):
        label = "USD"
    elif label in ("%", "percent", "percents", "per cent"):
        label = "percent"
    elif "point" in label or label in ("pp", "bp", "bps"):
        label = "basis_point" if label.startswith(("basis", "bp")) else "percentage_point"
    elif label in ("ratio", "times", "x", "×"):
        label = "ratio"
    elif label in ("day", "days"):
        label = "days"
    return Quantity(number, label, scale)


def _rounding(question: str) -> int | None:
    match = ROUNDING.search(question.lower())
    if not match:
        return None
    places = match["places"]
    if places is None:
        return 0
    return PLACES.index(places) if places in PLACES else int(places)


def _reference(sample: dict) -> tuple[str, Decimal] | None:
    gold = sample.get("gold_numeric")
    if gold:
        return gold["unit"], Decimal(str(gold["value"]))
    printed = _parse(sample.get("gold_answer", ""))
    if printed is None or printed.unit not in ("", "days") or printed.scale != 1:
        return None
    question = sample["question"]
    if printed.unit == "days" or re.search(r"\bdays?\b|\bcash conversion cycle\b", question, re.I):
        return "days", printed.number
    if re.search(r"\bstate (?:a )?0\b", question, re.I) and printed.number == 0:
        return "number", printed.number
    return None


def _display_factor(question: str, unit: str) -> Decimal:
    if unit == "USD":
        match = REQUESTED_SCALE.search(question)
        return Decimal(scale_of(match[1])) if match else Decimal(1)
    if unit == "ratio" and re.search(r"%|\bpercent(?:age|s)?\b", question, re.I):
        return Decimal("0.01")
    return Decimal(1)


def score_answer(sample: dict, prediction: str) -> bool | None:
    """Score one final quantity. Return None for narratives and ambiguous interpretations."""
    quantity = _parse(prediction)
    reference = _reference(sample)
    if quantity is None or reference is None:
        return None
    target_unit, target = reference
    display = _display_factor(sample["question"], target_unit)
    number, unit, scale = quantity
    if target_unit == "USD":
        if unit not in ("", "$", "USD"):
            return False
        if scale != 1:
            value = number * scale
        elif unit == "$" and display != 1:
            # A dollar sign alone can accompany the table scale or an absolute sum.
            return None
        else:
            value = number * (display if not unit else 1)
    elif target_unit == "ratio" and scale == 1:
        factors = {"": display, "percent": Decimal("0.01"), "ratio": Decimal(1)}
        if unit not in factors:
            return False
        value = number * factors[unit]
    elif target_unit in ("basis_point", "percentage_point") and scale == 1:
        if unit not in ("", "basis_point", "percentage_point"):
            return False
        value = number
        if unit and unit != target_unit:
            value = number / 100 if target_unit == "percentage_point" else number * 100
    elif target_unit in ("number", "days"):
        if unit not in ("", target_unit):
            return False
        value = number * scale
    else:
        return None
    places = _rounding(sample["question"])
    if places is not None:
        # Round in the units requested on the page, e.g. 2.84% -> 2.8%, not 0.0.
        quantum = Decimal(1).scaleb(-places)
        try:
            value = (value / display).quantize(quantum, rounding=ROUND_HALF_UP) * display
            target = (target / display).quantize(quantum, rounding=ROUND_HALF_UP) * display
        except InvalidOperation:
            return None
    return math.isclose(value, target, rel_tol=0.005, abs_tol=1e-6)
