"""Exercise the B/C ↔ D public interfaces E calls, replacing only model transport."""

import json
from unittest.mock import Mock

import pytest

from common.io_utils import ROOT, load_jsonl, public_sample
from modules import audit, calculator, grounding


def archived_case(results_file, samples_file, case_id):
    result = next(r for r in load_jsonl(ROOT / results_file) if r["id"] == case_id)
    sample = next(r for r in load_jsonl(ROOT / samples_file) if r["id"] == case_id)
    return public_sample(sample), result["raw_answer"]


def mock_verdict(case, request_id):
    fixture = next(r["audit"] for r in load_jsonl(ROOT / "results/D/mock_audits.jsonl")
                   if r["case"] == case)
    fields = ("checks", "error_types", "insufficient_evidence", "reason")
    return {"data": {k: fixture[k] for k in fields}, "request_id": request_id}


def test_b2_to_d2_and_back_with_feedback_and_schema_retry(monkeypatch):
    sample, accepted = archived_case("results/B/dev/B2_anchored.jsonl",
                                    "data/prepared/financebench_dev.jsonl", "financebench_id_00005")
    corrected = accepted["calls"][-1]
    prior_data = {**corrected["data"], "answer": "Working capital was positive in FY2021."}
    b_calls = Mock(side_effect=[{"data": prior_data, "request_id": "initial-b"}, corrected])
    d_calls = Mock(side_effect=[{"data": {}, "request_id": "malformed-d"},
                                mock_verdict("temporal_fail", "initial-d"),
                                mock_verdict("all_pass", "final-d")])
    monkeypatch.setattr(grounding, "call_llm", b_calls)
    monkeypatch.setattr(audit, "call_llm", d_calls)

    initial = grounding.grounded_generate(sample)
    findings = audit.detect_hallucination(sample, initial)
    revised = grounding.grounded_generate(sample, feedback=findings)
    final = audit.detect_hallucination(sample, revised)

    assert all(item["status"] == "ok" for item in (initial, findings, revised, final))
    assert findings["checks"]["temporal"] == "fail" and findings["is_error"]
    feedback_prompt = b_calls.call_args.args[1]
    assert '"temporal": "fail"' in feedback_prompt and "malformed-d" not in feedback_prompt
    assert revised["answer"] == accepted["answer"] and revised["anchors"] == accepted["anchors"]
    assert all(state == "pass" for state in final["checks"].values()) and final["risk"] == 0
    log = [call["request_id"] for item in (initial, findings, revised, final) for call in item["calls"]]
    assert log == ["initial-b", "malformed-d", "initial-d", corrected["request_id"], "final-d"]
    candidate = json.loads(d_calls.call_args.args[1])["candidate"]
    assert candidate["anchors"] == revised["anchors"] and "calls" not in candidate


@pytest.mark.parametrize("tool_failure", [False, True])
def test_c2_to_d2_owns_only_its_calls(tool_failure, monkeypatch):
    sample, archived = archived_case("results/C/test/C2_tool.jsonl",
                                     "data/prepared/finqa_test.jsonl", "AAL/2014/page_15.pdf-3")
    record = archived["calls"][-1]
    if tool_failure:
        plan = {**record["data"], "operations": [{"op": "divide", "args": [1, 0]}]}
        record = {"request_id": "zero-division-c", "data": plan}
    c_call = Mock(return_value=record)
    d_call = Mock(return_value=mock_verdict("all_pass", "d-after-c"))
    monkeypatch.setattr(calculator, "_call_llm", c_call)
    monkeypatch.setattr(audit, "call_llm", d_call)

    initial = {"answer": "1", "abstain": False, "status": "ok", "calls": [{"request_id": "b"}]}
    revised = calculator.numerical_verify(sample, initial)
    verdict = audit.detect_hallucination(sample, revised)

    assert json.loads(c_call.call_args.args[1])["initial_answer_to_check"] == "1"
    assert revised["calls"] == [record]
    if tool_failure:
        assert revised["status"] == verdict["status"] == "tool_error"
        assert verdict["is_error"] is None and verdict["calls"] == []
        d_call.assert_not_called()
    else:
        assert revised["status"] == verdict["status"] == "ok" and not verdict["is_error"]
        assert revised["answer"] == archived["answer"]
        candidate = json.loads(d_call.call_args.args[1])["candidate"]
        assert candidate["calculation"]["step_results"] == revised["calculation"]["step_results"]
        assert candidate["calculation"]["plan"]["operations"] == record["data"]["operations"]
        assert candidate["quotes"] == revised["quotes"] and "calls" not in candidate
        assert [c["request_id"] for c in verdict["calls"]] == ["d-after-c"]
