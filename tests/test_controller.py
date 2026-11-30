import json
from collections import Counter
from random import Random

import pytest

from common.io_utils import ROOT, load_jsonl, public_sample
from experiments import exp_e
from modules import controller


@pytest.mark.parametrize(("status", "abstain"), [
    ("ok", False), ("ok", True), ("api_error", False), ("parse_error", False),
])
def test_direct_preserves_b2_result(monkeypatch, status, abstain):
    sample = exp_e.samples_for("dev")[0]
    initial = {
        "answer": "INSUFFICIENT_EVIDENCE" if abstain else "42" if status == "ok" else "",
        "abstain": abstain,
        "status": status,
        "citations": ["e0"] if status == "ok" and not abstain else [],
        "calls": [{"cache_hit": True}],
    }

    def fake_generate(visible):
        assert visible == public_sample(sample)
        return initial

    monkeypatch.setattr(controller, "grounded_generate", fake_generate)
    result = controller.fintrust(sample, strategy="direct")
    assert {key: result[key] for key in initial} == initial
    assert result["initial_answer"] == {key: value for key, value in initial.items() if key != "calls"}
    assert result["route"] == "direct"
    assert result["initial_audit"] is result["final_audit"] is None


def test_frozen_samples():
    source = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads(exp_e.MANIFEST.read_text(encoding="utf-8"))
    groups = source["splits"] | source["stress"]["splits"]
    for split in ("dev", "test"):
        for group, ids in frozen[split].items():
            assert ids == Random(42).sample(sorted(groups[group]["ids"]), len(ids))
    dev = exp_e.samples_for("dev")
    test = exp_e.samples_for("test")
    assert Counter(row["dataset"] for row in dev[:10]) == {"financebench": 5, "finqa": 5}
    assert Counter((row["dataset"], row["answerable"]) for row in test) == {
        ("financebench", True): 20, ("finqa", True): 20, ("financebench", False): 10,
    }
    assert {row["parent_id"] for row in dev}.isdisjoint(row["parent_id"] for row in test)


def test_e0_resume_retries_failures_and_skips_success(monkeypatch, tmp_path):
    monkeypatch.setattr(exp_e, "RESULTS", tmp_path)
    statuses = iter(("api_error", "ok"))

    def fake_fintrust(sample, strategy):
        status = next(statuses)
        return {
            "status": status, "answer": "42" if status == "ok" else "", "abstain": False,
            "route": strategy, "calls": [{"cache_hit": True, "input_tokens": 20, "output_tokens": 3}],
        }

    monkeypatch.setattr(exp_e, "fintrust", fake_fintrust)
    with pytest.raises(RuntimeError, match="API failure saved"):
        exp_e.run(limit=1)
    assert exp_e.run(limit=1) == 1
    assert exp_e.run(limit=1) == 0
    rows = load_jsonl(tmp_path / "E0_direct.jsonl")
    assert [row["status"] for row in rows] == ["api_error", "ok"]
    assert rows[1]["api_calls"] == 0
    assert rows[1]["logical_calls"] == 1
    assert rows[1]["input_tokens"] == 20


@pytest.mark.parametrize(("strategy", "changes", "missing", "expected", "count"), [
    ("adaptive", {}, False, "pass", 2),
    ("adaptive", {}, True, "missing", 2),
    ("adaptive", {"numerical": "fail"}, False, "calculator", 4),
    ("adaptive", {"unit": "fail", "temporal": "fail"}, False, "regenerate", 4),
    ("adaptive", {"unit": "fail", "evidence": "unknown"}, False, "regenerate", 4),
    ("adaptive", dict.fromkeys(("entity", "temporal", "numerical", "unit", "evidence"), "na"),
     False, "regenerate", 4),
    ("full", {}, True, "calculator", 4),
])
def test_integrated_routes(monkeypatch, strategy, changes, missing, expected, count):
    sample = {**exp_e.samples_for("dev")[0], "question_type": "numerical"}
    answer = {"answer": "42", "status": "ok", "abstain": False, "calls": [{"call_key": "generation"}]}
    checks = dict.fromkeys(("entity", "temporal", "numerical", "unit", "evidence"), "pass")
    audits = iter((
        {"checks": {**checks, **changes}, "insufficient_evidence": missing,
         "status": "ok", "calls": [{"call_key": "initial-audit"}]},
        {"checks": {**checks, "evidence": "unknown"}, "insufficient_evidence": False,
         "status": "ok", "calls": [{"call_key": "final-audit"}]},
    ))
    monkeypatch.setattr(controller, "grounded_generate", lambda visible, feedback=None: answer)
    monkeypatch.setattr(controller, "numerical_verify", lambda visible, initial: answer)
    monkeypatch.setattr(controller, "detect_hallucination", lambda visible, candidate: next(audits))
    result = controller.fintrust(sample, strategy)
    assert result["route"] == expected
    assert len(result["calls"]) == count
    assert result["abstain"] == (expected != "pass")
    assert (result["final_audit"] is not None) == (count == 4)


@pytest.mark.parametrize("status", ["api_error", "parse_error", "tool_error"])
def test_repair_failure_is_not_a_business_abstention(monkeypatch, status):
    sample = {**exp_e.samples_for("dev")[0], "question_type": "numerical"}
    initial = {"answer": "42", "status": "ok", "abstain": False, "calls": [{}]}
    audit = {"status": "ok", "insufficient_evidence": False, "calls": [{}],
             "checks": {"entity": "pass", "temporal": "pass", "numerical": "fail",
                        "unit": "pass", "evidence": "pass"}}
    monkeypatch.setattr(controller, "detect_hallucination", lambda *_: pytest.fail("unexpected reaudit"))
    monkeypatch.setattr(controller, "numerical_verify", lambda *_: {"status": status, "calls": [{}]})
    result = controller.fintrust(sample, initial=initial, initial_audit=audit)
    assert result["status"] == status
    assert not result["abstain"]
    assert len(result["calls"]) == 3
