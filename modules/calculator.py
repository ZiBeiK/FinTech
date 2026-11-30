"""C2 arithmetic and the Answer interface used by the FinTrust controller."""

import json
import operator
import re
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path


OPS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}
PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "C2.txt"
CURRENCY = re.compile(r"(USD|EUR|GBP|CNY|JPY|HKD|CAD|AUD|CHF)(?:_(thousand|million|billion|trillion))?")
SCALE = {None: 0, "thousand": 3, "million": 6, "billion": 9, "trillion": 12}

#把输入转成十进制数
def _number(value):
    if type(value) not in (str, int, float, Decimal):
        raise ValueError("Expected a decimal number")
    number = Decimal(str(value))
    if not number.is_finite() or len(number.as_tuple().digits) > 100:
        raise ValueError("Expected a finite number with at most 100 digits")
    return number

#换算金额的数量级
def _convert_currency(value, source_unit, calculation_unit):
    source = CURRENCY.fullmatch(source_unit)
    target = CURRENCY.fullmatch(calculation_unit)
    if not source or not target or source[1] != target[1]:
        raise ValueError("Currency scaling requires two units of the same currency")
    return value.scaleb(SCALE[source[2]] - SCALE[target[2]])

#执行整份计算计划
def _execute(plan):
    operands = {}
    for name, operand in plan["operands"].items():
        value = _number(operand["value"])
        if "calculation_unit" in operand:
            value = _convert_currency(value, operand["unit"], operand["calculation_unit"])
        operands[name] = value

    results = []
#把运算参数解析成数字
    def resolve(argument):
        if isinstance(argument, str):
            if argument.startswith("#"):
                if re.fullmatch(r"#[0-9]", argument) and int(argument[1]) < len(results):
                    return results[int(argument[1])]
                raise ValueError("Invalid reference to an earlier step")
            if argument in operands:
                return operands[argument]
        elif type(argument) in (int, float) and argument in (0, 1, 100):
            return _number(argument)
        raise ValueError("Unknown operand or unsupported constant")

    steps = plan["operations"]
    if not 1 <= len(steps) <= 10:
        raise ValueError("Expected one to ten operations")
    for step in steps:
        if step["op"] not in OPS:
            raise ValueError("Unsupported operation")
        left, right = map(resolve, step["args"])
        if step["op"] in ("add", "subtract", "divide"):
            direct_units = []
            for argument in step["args"]:
                operand = plan["operands"].get(argument, {})
                unit = operand.get("calculation_unit", operand.get("unit", ""))
                if CURRENCY.fullmatch(unit):
                    direct_units.append(unit)
            if len(direct_units) == 2 and direct_units[0] != direct_units[1]:
                raise ValueError("Convert direct currency operands to the same unit first")
        if step["op"] == "divide" and right == 0:
            raise ValueError("Division by zero")
        result = OPS[step["op"]](left, right)
        if not result.is_finite():
            raise ValueError("Non-finite result")
        results.append(result)
    return results

#单独运行计算器，取得最终数值
def execute_program(plan):
    """Return the final Decimal after executing the supported arithmetic steps."""
    with localcontext(prec=34):
        return _execute(plan)[-1]

#控制数字的显示方式
def _decimal_text(value, decimal_places=None):
    if not value.is_finite() or (value and abs(value.adjusted()) > 100):
        raise ValueError("Result is outside the supported display range")
    if decimal_places is not None:
        with localcontext(prec=120):
            rounded = value.quantize(Decimal(1).scaleb(-decimal_places))
        return format(rounded.copy_abs() if not rounded else rounded, "f")
    if value == 0:
        return "0"
    rendered = format(value, "f")
    return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered

#把数字写成最终答案
def format_result(value, result_unit, *, output_format=None, decimal_places=None):
    """Render a Decimal in the specified financial unit."""
    currency = CURRENCY.fullmatch(result_unit)
    if result_unit == "ratio" and output_format == "percent":
        with localcontext(prec=34):
            value = value.scaleb(2)
        result_unit = "percent"
    number = _decimal_text(value, decimal_places)
    if currency:
        return " ".join(part for part in (currency[1], number, currency[2]) if part)
    if result_unit == "percent":
        return number + "%"
    if result_unit == "percentage_point":
        suffix = "point" if abs(Decimal(number)) == 1 else "points"
        return f"{number} percentage {suffix}"
    if result_unit in {"ratio", "number"}:
        return number
    raise ValueError("Unsupported result unit")

#检查计划结构和证据引用
def validate_plan(plan, evidence):
    """Check the model response shape and resolve its evidence citations."""
    if not isinstance(plan, dict) or type(plan.get("abstain")) is not bool:
        raise ValueError("Expected a JSON object with a boolean abstain field")
    if plan["abstain"]:
        return []

    operands = plan.get("operands")
    operations = plan.get("operations")
    unit = plan.get("result_unit")
    citations = plan.get("citations")
    if not isinstance(operands, dict) or not operands or not isinstance(operations, list):
        raise ValueError("Expected operands and operations")
    if not isinstance(unit, str) or not isinstance(citations, list) or not citations:
        raise ValueError("Expected a result unit and evidence citations")
    if "output_format" in plan and (
        unit != "ratio" or plan["output_format"] not in ("decimal", "percent")
    ):
        raise ValueError("output_format must specify the display of a ratio")
    places = plan.get("decimal_places")
    if places is not None and (type(places) is not int or not 0 <= places <= 12):
        raise ValueError("decimal_places must be between 0 and 12")

    evidence_text = {item["id"]: item["text"] for item in evidence}
    if any(not isinstance(ref, str) or ref not in evidence_text for ref in citations):
        raise ValueError("Citation does not identify supplied evidence")
    for name, operand in operands.items():
        if not name or name.startswith("#") or not isinstance(operand, dict):
            raise ValueError("Invalid operand")
        if type(operand.get("value")) not in (str, int, float):
            raise ValueError("Operand is missing a numeric value")
        if any(not isinstance(operand.get(field), str) for field in ("unit", "evidence_id", "raw")):
            raise ValueError("Operand is missing unit, evidence_id, or raw")
        if operand["evidence_id"] not in citations:
            raise ValueError("Operand evidence is missing from citations")
        if "calculation_unit" in operand and not isinstance(operand["calculation_unit"], str):
            raise ValueError("Invalid calculation unit")
    for step in operations:
        if not isinstance(step, dict) or not isinstance(step.get("op"), str):
            raise ValueError("Invalid operation structure")
        if not isinstance(step.get("args"), list) or len(step["args"]) != 2:
            raise ValueError("Each operation requires exactly two arguments")
    return [{"id": ref, "text": evidence_text[ref]} for ref in dict.fromkeys(citations)]

#调用公共模型客户端
def _call_llm(system, user):
    # Import lazily so the standalone arithmetic works without E's client.
    from common.llm_client import call_llm

    return call_llm(system, user, json_mode=True)

#组装模型请求并取得计算计划
def generate_plan(sample, answer=None):
    """Return the shared client's call record, including its parsed JSON data."""
    payload = {
        "question": sample["question"],
        "context": sample["context"],
        "evidence": [
            {"id": item["id"], "text": item["text"]} for item in sample["evidence"]
        ],
    }
    if isinstance(answer, dict) and isinstance(answer.get("answer"), str):
        payload["initial_answer_to_check"] = answer["answer"]
    return _call_llm(PROMPT.read_text(encoding="utf-8"), json.dumps(payload, ensure_ascii=False))

#完成一次完整纠错
def numerical_verify(sample, answer):
    """Compute a fresh answer for E from public evidence and the C2 plan."""
    revised = {
        "answer": "",
        "abstain": False,
        "citations": [],
        "quotes": [],
        "calculation": None,
        "status": "ok",
        "calls": [],
    }
    try:
        record = generate_plan(sample, answer)
    except ValueError as error:
        # The documented client raises ValueError for malformed model responses.
        revised.update(status="parse_error", error=str(error))
        return revised
    except Exception as error:
        revised.update(status="api_error", error=type(error).__name__)
        return revised

    if not isinstance(record, dict):
        revised.update(status="parse_error", error="Expected a shared client call record")
        return revised
    revised["calls"].append(record)
    plan = record.get("data")
    try:
        quotes = validate_plan(plan, sample["evidence"])
    except (KeyError, TypeError, ValueError) as error:
        revised.update(status="parse_error", error=str(error))
        return revised
    if plan["abstain"]:
        revised.update(answer="INSUFFICIENT_EVIDENCE", abstain=True)
        return revised

    unit = plan["result_unit"]
    output_format = plan.get("output_format")
    if unit == "ratio" and output_format is None:
        if re.search(r"\b(?:percent|percentage)\b|%", sample["question"], re.IGNORECASE):
            output_format = "percent"
    try:
        with localcontext(prec=34):
            results = _execute(plan)
        rendered = format_result(
            results[-1], unit, output_format=output_format,
            decimal_places=plan.get("decimal_places"),
        )
    except (DecimalException, KeyError, TypeError, ValueError) as error:
        revised.update(status="tool_error", error=str(error))
        return revised

    revised.update(
        answer=rendered,
        citations=[quote["id"] for quote in quotes],
        quotes=quotes,
        calculation={
            "plan": plan,
            "step_results": [str(result) for result in results],
            "value": str(results[-1]),
            "unit": unit,
            "output_format": output_format,
        },
    )
    return revised
