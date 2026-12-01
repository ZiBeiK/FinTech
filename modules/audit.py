"""D0 general judge and D2 financial audit for the FinTrust controller."""

import json

from common.io_utils import ROOT

DIMENSIONS = ("entity", "temporal", "numerical", "unit", "evidence")
ERROR_TYPES = (*DIMENSIONS, "arithmetic", "other")
SCORES = {"pass": 0.0, "unknown": 0.5, "fail": 1.0}
PROMPTS = {
    name: (ROOT / "prompts" / filename).read_text(encoding="utf-8")
    for name, filename in (("D0_general", "D0.txt"), ("D2_multi", "D2.txt"))
}
METHODS = {"general": "D0_general", "multi": "D2_multi", **{k: k for k in PROMPTS}}
RETRY = "\nReturn one complete JSON object with all specified fields and types."


def call_llm(system, user, *, json_mode=True):
    # Importing and using the scoring helpers must work without API credentials.
    from common.llm_client import call_llm as shared_call

    return shared_call(system, user, json_mode=json_mode)


def risk_score(checks):
    """Mean severity across applicable dimensions, including ablation subsets."""
    values = [SCORES[value] for value in checks.values() if value != "na"]
    return sum(values) / len(values) if values else 1.0


def predict_error(checks, insufficient_evidence, abstain):
    """Frozen binary decision. The controller also acts on individual unknowns."""
    if abstain:
        return not insufficient_evidence
    applicable = [value for value in checks.values() if value != "na"]
    return insufficient_evidence or not applicable or "fail" in applicable


def _fields(record, keys):
    if not isinstance(record, dict):
        raise ValueError("Expected a candidate object")
    fields = {key: record[key] for key in keys if key in record}
    for key, value in fields.items():
        values = value if key in ("args", "steps", "step_results") else [value]
        if not isinstance(values, list) or any(
            item is not None and type(item) not in (str, int, float) for item in values
        ):
            raise ValueError("Invalid candidate field type")
    return fields


def _calculation(calculation):
    # B uses free text, C1 has written steps and C2 has an executed plan.
    if isinstance(calculation, str):
        return calculation
    visible = _fields(calculation, ("steps", "step_results", "value", "unit", "output_format"))
    if "plan" in calculation:
        plan = calculation["plan"]
        visible["plan"] = {
            **_fields(plan, ("result_unit", "output_format", "decimal_places")),
            "operands": {
                name: _fields(operand, ("value", "unit", "calculation_unit", "evidence_id", "raw"))
                for name, operand in plan["operands"].items()
            },
            "operations": [_fields(op, ("op", "args")) for op in plan["operations"]],
        }
    return visible


def _payload(sample, answer):
    if not all(isinstance(sample[key], str) for key in ("question", "context")):
        raise ValueError("Expected text question and document")
    text, abstain = answer["answer"], answer["abstain"]
    if not isinstance(text, str) or not text.strip() or type(abstain) is not bool:
        raise ValueError("Expected an answer string and boolean abstain")
    if (text.strip() == "INSUFFICIENT_EVIDENCE") != abstain:
        raise ValueError("Inconsistent answer and abstain fields")
    citations, quotes = answer.get("citations", []), answer.get("quotes", [])
    if not isinstance(citations, list) or not all(isinstance(cid, str) for cid in citations):
        raise ValueError("Invalid candidate citations")
    if not isinstance(quotes, list) or not all(
        isinstance(q, dict) and isinstance(q.get("id"), str) and isinstance(q.get("text"), str)
        for q in quotes
    ):
        raise ValueError("Invalid candidate quotations")
    candidate = {
        "answer": text, "abstain": abstain, "citations": citations,
        "quotes": [_fields(q, ("id", "text")) for q in quotes],
    }
    if answer.get("calculation") is not None:
        candidate["calculation"] = _calculation(answer["calculation"])
    if answer.get("anchors") is not None:
        candidate["anchors"] = _fields(answer["anchors"], ("entity", "period", "metric", "unit"))
    # The canonical public context already contains the complete [ID]-prefixed
    # document. Passing it once avoids duplicating long financial tables.
    return json.dumps({"question": sample["question"], "document": sample["context"],
                       "candidate": candidate}, ensure_ascii=False, allow_nan=False)


def _parse(data, method, abstain):
    if not isinstance(data, dict) or not isinstance(data.get("reason"), str) or not data["reason"].strip():
        raise ValueError("Expected a JSON object with a nonempty reason")
    verdict = {"reason": data["reason"].strip()}
    if method == "D0_general":
        if type(data.get("is_error")) is not bool:
            raise ValueError("Expected a boolean is_error")
        return {**verdict, "is_error": data["is_error"]}
    checks = data.get("checks")
    if not isinstance(checks, dict) or set(checks) != set(DIMENSIONS) or any(
        value not in ("pass", "unknown", "fail", "na") for value in checks.values()
    ):
        raise ValueError("Expected all five named checks with valid states")
    insufficient, types = data.get("insufficient_evidence"), data.get("error_types")
    if type(insufficient) is not bool:
        raise ValueError("Expected a boolean insufficient_evidence")
    if not isinstance(types, list) or any(kind not in ERROR_TYPES for kind in types):
        raise ValueError("Invalid error_types")
    return {
        **verdict, "checks": {key: checks[key] for key in DIMENSIONS},
        "insufficient_evidence": insufficient, "error_types": list(dict.fromkeys(types)),
        "risk": risk_score(checks), "is_error": predict_error(checks, insufficient, abstain),
    }


def _failure(status, reason, calls):
    return {"status": status, "reason": reason, "is_error": None, "risk": None, "calls": calls}


def detect_hallucination(sample, answer, method="multi"):
    """Return only this judge's logical calls; upstream Answer calls belong to E."""
    if method not in METHODS:
        raise ValueError(f"Unsupported audit method: {method}")
    method = METHODS[method]
    status = answer.get("status", "ok")
    if status != "ok":
        if status not in ("parse_error", "api_error", "tool_error"):
            status = "parse_error"
        return _failure(status, "Upstream candidate has a technical failure.", [])
    try:
        user = _payload(sample, answer)
    except (KeyError, TypeError, ValueError, AttributeError):
        return _failure("parse_error", "Invalid audit input.", [])

    calls = []
    for attempt in range(2):
        system = PROMPTS[method] + (RETRY if attempt else "")
        try:
            record = call_llm(system, user, json_mode=True)
        except Exception as exc:
            # The shared client raises before returning usage for rejected JSON
            # and transport failures. Preserve the attempt without inventing tokens.
            status = "parse_error" if isinstance(exc, ValueError) else "api_error"
            error = type(exc).__name__
            calls.append({"status": status, "error": error, "cache_hit": None})
            if status == "api_error":
                return _failure(status, error, calls)
            continue
        calls.append(record)
        try:
            verdict = _parse(record["data"], method, answer["abstain"])
        except (KeyError, TypeError, ValueError) as exc:
            error = str(exc)
            continue
        return {**verdict, "status": "ok", "calls": calls}
    return _failure("parse_error", error, calls)
