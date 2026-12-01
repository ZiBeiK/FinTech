"""Error-type-aware orchestration for FinTrust."""
from common.io_utils import public_sample
from modules.audit import detect_hallucination
from modules.calculator import numerical_verify
from modules.grounding import grounded_generate

STRATEGIES = ("direct", "full", "adaptive")
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


def _without_calls(record):
    return {key: value for key, value in record.items() if key != "calls"} if record is not None else None


def _passes(audit):
    applicable = [value for value in audit["checks"].values() if value != "na"]
    return bool(applicable) and all(value == "pass" for value in applicable)


def _abstain():
    return {
        "answer": INSUFFICIENT, "abstain": True, "citations": [], "quotes": [],
        "calculation": None, "status": "ok",
    }


def _adaptive_route(sample, initial, audit):
    checks = audit["checks"]
    if initial["abstain"] or "unknown" in checks.values() or any(
        checks[key] == "fail" for key in ("entity", "temporal", "evidence")
    ):
        return "regenerate"
    if sample["question_type"] == "numerical" and any(
        checks[key] == "fail" for key in ("numerical", "unit")
    ):
        return "calculator"
    return "regenerate"


def fintrust(sample: dict, strategy: str = "adaptive", *, initial=None, initial_audit=None) -> dict:
    """Run one strategy, optionally reusing recorded B2 and initial audit results."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported strategy: {strategy}")

    visible = public_sample(sample)
    if initial is None:
        initial = grounded_generate(visible)
    calls = list(initial["calls"])
    audit = revised = final_audit = None
    route = "direct"

    def pack(answer):
        return {
            **answer, "calls": calls, "route": route,
            "initial_answer": _without_calls(initial), "initial_audit": audit,
            "revised_answer": _without_calls(revised), "final_audit": final_audit,
            "initial_calls": initial["calls"],
        }

    def failure(stage):
        return pack({
            **_abstain(), "answer": "", "abstain": False, "status": stage["status"],
            "error": stage.get("error") or stage.get("reason"),
        })

    if initial["status"] != "ok" or strategy == "direct":
        return pack(initial)

    route = "audit"
    audit = initial_audit if initial_audit is not None else detect_hallucination(visible, initial)
    calls.extend(audit["calls"])
    if audit["status"] != "ok":
        return failure(audit)

    if strategy == "adaptive":
        if audit["insufficient_evidence"]:
            route = "missing"
            return pack(_abstain())
        if not initial["abstain"] and _passes(audit):
            route = "pass"
            return pack(initial)
        route = _adaptive_route(visible, initial, audit)
    else:
        route = "calculator" if visible["question_type"] == "numerical" else "regenerate"

    if route == "calculator":
        revised = numerical_verify(visible, initial)
    else:
        revised = grounded_generate(visible, feedback=audit)
    calls.extend(revised["calls"])
    if revised["status"] != "ok":
        return failure(revised)

    final_audit = detect_hallucination(visible, revised)
    calls.extend(final_audit["calls"])
    if final_audit["status"] != "ok":
        return failure(final_audit)
    if revised["abstain"] or final_audit["insufficient_evidence"] or not _passes(final_audit):
        return pack(_abstain())
    return pack(revised)
