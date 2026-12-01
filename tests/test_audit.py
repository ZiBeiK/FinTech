import json

import pytest

from common.io_utils import ROOT, load_jsonl
from modules import audit


def checks(**changes):
    return {**dict.fromkeys(audit.DIMENSIONS, "pass"), **changes}


def multi(**changes):
    return {"checks": checks(), "error_types": [], "insufficient_evidence": False,
            "reason": "The reported amount agrees.", **changes}


def mock_client(monkeypatch, *responses):
    replies = iter(responses)
    requests = []

    def call(system, user, *, json_mode):
        assert json_mode
        requests.append((system, user))
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return {"data": reply, "input_tokens": 20, "output_tokens": 10, "cache_hit": False}

    monkeypatch.setattr(audit, "call_llm", call)
    return requests


@pytest.fixture
def sample():
    return {"id": "SECRET_ENTITY_ERROR", "parent_id": "SECRET_PARENT", "question": "Revenue?",
            "context": "[e0] Revenue was $2.", "gold_answer": "SECRET_GOLD"}


@pytest.fixture
def answer():
    return {"answer": "$2", "abstain": False, "citations": ["e0"],
            "quotes": [{"id": "e0", "text": "Revenue was $2.", "review": "SECRET_LABEL"}],
            "status": "ok", "calls": [{"raw": "SECRET_HISTORY"}], "condition": "SECRET_VARIANT"}


def test_pair_receives_identical_blinded_payload(monkeypatch, sample, answer):
    answer["anchors"] = {"entity": "Firm", "gold": "SECRET_ANCHOR"}
    answer["calculation"] = {
        "plan": {"operands": {"a": {"value": 1, "raw": "1", "label": "SECRET_OPERAND"}},
                 "operations": [{"op": "add", "args": ["a", "a"], "eval": "SECRET_OP"}]},
        "value": "2", "step_results": ["2"], "gold_numeric": "SECRET_TRACE",
    }
    requests = mock_client(monkeypatch, {"is_error": False, "reason": "Supported."},
                           multi(risk=0.99, is_error=True))
    general = audit.detect_hallucination(sample, answer, "D0_general")
    structured = audit.detect_hallucination(sample, answer)
    assert general["is_error"] is False and "checks" not in general and "risk" not in general
    assert structured["is_error"] is False and structured["risk"] == 0
    assert len(general["calls"]) == len(structured["calls"]) == 1
    assert requests[0][0] != requests[1][0] and requests[0][1] == requests[1][1]
    assert "SECRET" not in requests[0][1]
    data = json.loads(requests[0][1])
    assert data["candidate"]["calculation"]["plan"]["operations"] == [{"op": "add", "args": ["a", "a"]}]
    assert data["candidate"]["anchors"] == {"entity": "Firm"}


@pytest.mark.parametrize("states,insufficient,abstain,expected,risk", [
    ({"unit": "na", "evidence": "pass"}, False, False, False, 0.0),
    ({"entity": "unknown", "unit": "pass", "evidence": "na"}, False, False, False, 0.25),
    ({"numerical": "fail", "unit": "pass"}, False, False, True, 0.5),
    ({"numerical": "na"}, False, False, True, 1.0),
    ({}, False, False, True, 1.0),
    ({"evidence": "pass"}, True, True, False, 0.0),
    ({"evidence": "pass"}, True, False, True, 0.0),
    ({"evidence": "fail"}, False, True, True, 1.0),
])
def test_frozen_rule_and_ablation(states, insufficient, abstain, expected, risk):
    assert audit.predict_error(states, insufficient, abstain) is expected
    assert audit.risk_score(states) == risk


@pytest.mark.parametrize("bad", [
    multi(checks={"evidence": "pass"}), multi(checks=checks(entity="maybe")),
    multi(error_types=["gold"]), multi(insufficient_evidence="yes"), multi(reason=""),
    multi(checks=checks(extra="pass")), {"is_error": True},
])
def test_schema_retry_keeps_both_calls(monkeypatch, sample, answer, bad):
    valid = multi(checks=checks(numerical="fail"), error_types=["numerical", "arithmetic"])
    requests = mock_client(monkeypatch, bad, valid)
    report = audit.detect_hallucination(sample, answer)
    assert report["status"] == "ok" and report["is_error"] and report["risk"] == 0.2
    assert report["error_types"] == ["numerical", "arithmetic"]
    assert requests[0][0] != requests[1][0] and requests[0][1] == requests[1][1]
    assert [r["data"] for r in report["calls"]] == [bad, valid]


def test_invalid_output_and_transport_have_no_financial_verdict(monkeypatch, sample, answer):
    mock_client(monkeypatch, ValueError("JSON"), {"is_error": 1, "reason": "Wrong type."})
    malformed = audit.detect_hallucination(sample, answer, "general")
    assert malformed["status"] == "parse_error" and malformed["is_error"] is None
    assert len(malformed["calls"]) == 2 and malformed["calls"][0]["status"] == "parse_error"
    mock_client(monkeypatch, RuntimeError("SECRET_CONNECTION"))
    offline = audit.detect_hallucination(sample, answer)
    assert offline["status"] == "api_error" and offline["is_error"] is offline["risk"] is None
    assert len(offline["calls"]) == 1 and "SECRET" not in str(offline)


def test_bad_upstream_and_malformed_candidate_are_never_sent(monkeypatch, sample, answer):
    requests = mock_client(monkeypatch)
    for fields, expected in [
        ({"status": "tool_error"}, "tool_error"),
        ({"answer": "INSUFFICIENT_EVIDENCE"}, "parse_error"),
        ({"calculation": {"steps": [{"gold": "SECRET"}]}}, "parse_error"),
    ]:
        result = audit.detect_hallucination(sample, {**answer, **fields})
        assert result["status"] == expected and result["is_error"] is None and result["calls"] == []
    assert not requests


def test_refusal_decision_uses_document_sufficiency(monkeypatch, sample, answer):
    candidate = {**answer, "answer": "INSUFFICIENT_EVIDENCE", "abstain": True, "quotes": [], "citations": []}
    mock_client(monkeypatch, multi(insufficient_evidence=True), multi(checks=checks(evidence="fail")))
    justified = audit.detect_hallucination({**sample, "context": ""}, candidate)
    unjustified = audit.detect_hallucination(sample, candidate)
    assert justified["insufficient_evidence"] and not justified["is_error"]
    assert not unjustified["insufficient_evidence"] and unjustified["is_error"]


def test_e_routing_fixtures_are_consistent():
    rows = load_jsonl(ROOT / "results" / "D" / "mock_audits.jsonl")
    assert {r["case"] for r in rows} == {
        "all_pass", "numerical_fail", "temporal_fail", "insufficient_evidence", "unknown",
    }
    for row in rows:
        item = row["audit"]
        assert item["status"] == "ok" and item["calls"] == []
        parsed = audit._parse(item, "D2_multi", abstain=False)
        assert parsed["risk"] == pytest.approx(item["risk"])
        assert parsed["is_error"] is item["is_error"]
