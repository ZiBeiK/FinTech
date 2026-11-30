import json
import sys
from types import SimpleNamespace

import pytest

from common.io_utils import append_jsonl, load_jsonl
from experiments import evaluate_b as ev


def sample(sample_id="q"):
    return {
        "id": sample_id, "question": "How many units did Acme sell?",
        "evidence": [{"id": "e0", "text": "Acme sold 25 units."}],
        "gold_answer": "25", "gold_numeric": {"value": 25, "unit": "count"},
        "answerable": True,
    }


def answer():
    return {
        "answer": "25", "abstain": False, "status": "ok",
        "citations": ["e0"], "quotes": [{"id": "e0", "text": "25 units"}],
    }


def row(sample_id="q", method="B2_anchored", condition="clean"):
    fact, response = sample(sample_id), answer()
    return {
        "id": sample_id, "method": method, "config_hash": "abc", "condition": condition,
        "prediction": response["answer"], "raw_answer": response, "abstain": False,
        "status": "ok", "answerable": True, **ev.evaluate_b(fact, response),
    }


def labels(**updates):
    return {"correct": True, "evidence_supported": True, "hallucination": False,
            "reason": "The cited sentence states the final count.", **updates}


def test_citation_availability_and_semantic_support_are_distinct():
    fact = sample()
    response = answer()
    archived = {k: response[k] for k in ("answer", "abstain", "status")}
    missing = ev.evaluate_b(fact, archived)
    assert missing["citation_present"] is missing["citation_valid"] is missing["evidence_supported"] is None
    uncited = ev.evaluate_b(fact, {**response, "citations": [], "quotes": []})
    assert uncited["citation_present"] is uncited["citation_valid"] is uncited["evidence_supported"] is False
    invalid = ev.evaluate_b(fact, {**response, "quotes": [{"id": "e0", "text": "26 units"}]})
    assert invalid["citation_present"] is True
    assert invalid["citation_valid"] is invalid["evidence_supported"] is False
    valid = ev.evaluate_b(fact, response)
    assert valid["citation_valid"] is True and valid["evidence_supported"] is None


def test_independent_judge_is_blind_and_resumable(tmp_path, monkeypatch):
    current = row()
    current["raw_answer"].update({"anchors": {"metric": "units"}, "calls": [{"data": "private metadata"}]})
    inputs = []
    def judge(system, user):
        assert "JSON" in system
        payload = json.loads(user)
        assert payload["candidate"] == payload["reference_answer"] == "25"
        assert payload["citations"] == ["e0"] and payload["evidence"] == sample()["evidence"]
        assert not (payload.keys() & {"method", "id", "condition", "anchors", "raw_answer", "calls"})
        assert current["method"] not in user and "private metadata" not in user
        inputs.append(payload)
        return {"data": labels(), "input_tokens": 111, "output_tokens": 22, "cache_hit": False}
    monkeypatch.setitem(sys.modules, "common.llm_client", SimpleNamespace(call_llm=judge))
    facts = {"q": sample()}
    ev.run_judge([current], facts, tmp_path)
    ev.run_judge([current], facts, tmp_path)
    assert len(inputs) == 1
    receipt, = load_jsonl(tmp_path / "judge.jsonl")
    assert receipt["status"] == "ok" and receipt["calls"][0]["input_tokens"] == 111


def write_first_judge(directory, current, **votes):
    append_jsonl(directory / "judge.jsonl", {
        "review_id": ev.review_id(current), "version": ev.judge_version(), "status": "ok",
        "labels": labels(**votes), "calls": [{"input_tokens": 11, "output_tokens": 7}],
    })


@pytest.mark.parametrize("final_vote", [False, True, None])
def test_conflicting_labels_receive_blind_support_only_check(tmp_path, monkeypatch, final_vote):
    # The reference grader considers the answer incorrect. Support may still be
    # affirmed if the cited evidence justifies an alternative interpretation.
    current = {**row(), "correct": False}
    current["raw_answer"]["calculation"] = "20 + 5 = 25"
    fact = sample()
    fact["gold_answer"] = "reference-only sentinel"
    fact["evidence"].append({"id": "d0", "text": "uncited sentinel"})
    write_first_judge(tmp_path, current, correct=True, evidence_supported=True)
    original = (tmp_path / "judge.jsonl").read_bytes()
    append_jsonl(tmp_path / "support_checks.jsonl", {
        "review_id": ev.review_id(current), "version": "obsolete", "status": "ok",
        "labels": {"evidence_supported": True, "reason": "Older rubric"}, "calls": [],
    })
    before, = ev.apply_judgments([current], tmp_path)
    assert before["support_check_status"] == "pending" and before["evidence_supported"] is None
    calls = []
    def check(system, user):
        assert "recompute" in system and "JSON" in system
        assert json.loads(user) == {
            "question": fact["question"], "cited_passages": [fact["evidence"][0]],
            "candidate": current["prediction"], "calculation": "20 + 5 = 25",
        }
        calls.append(user)
        return {"data": {"evidence_supported": final_vote, "reason": "Calculated from the cited figures."},
                "input_tokens": 53, "output_tokens": 13, "cache_hit": False}
    monkeypatch.setitem(sys.modules, "common.llm_client", SimpleNamespace(call_llm=check))
    for _ in range(2):
        ev.run_judge([current, current], {"q": fact}, tmp_path)
    assert len(calls) == 1 and (tmp_path / "judge.jsonl").read_bytes() == original
    scored, = ev.apply_judgments([current], tmp_path)
    assert scored["correct"] is False and scored["first_judge_support"] is True
    assert scored["evidence_supported"] is final_vote and scored["grade_source"] == "support_check"
    assert scored["support_check_status"] == "ok"
    check_receipt = load_jsonl(tmp_path / "support_checks.jsonl")[-1]
    assert check_receipt["version"] == ev.support_version()
    assert check_receipt["calls"][0]["input_tokens"] == 53 and check_receipt["elapsed_s"] >= 0


def test_invalid_citation_still_requires_factual_grade(tmp_path, monkeypatch):
    current = {**row(), "correct": True, "citation_valid": False, "evidence_supported": False}
    monkeypatch.setitem(sys.modules, "common.llm_client", SimpleNamespace(
        call_llm=lambda *_: {"data": labels(), "cache_hit": False}))
    ev.run_judge([current], {"q": sample()}, tmp_path)
    scored, = ev.apply_judgments([current], tmp_path)
    assert scored["hallucination"] is False and scored["evidence_supported"] is False
    assert scored["first_judge_support"] is True and scored["support_check_status"] is None
    assert not (tmp_path / "support_checks.jsonl").exists()


def test_unknown_first_vote_and_failed_second_check_remain_unresolved(tmp_path, monkeypatch):
    current = {**row(), "correct": True}
    write_first_judge(tmp_path, current, evidence_supported=None)
    output = iter([{}, {}, {"evidence_supported": True, "reason": "Supported by the cited table."}])
    monkeypatch.setitem(sys.modules, "common.llm_client", SimpleNamespace(
        call_llm=lambda *_: {"data": next(output), "cache_hit": False}))
    ev.run_judge([current], {"q": sample()}, tmp_path)
    scored, = ev.apply_judgments([current], tmp_path)
    assert scored["evidence_supported"] is None and scored["support_check_status"] == "parse_error"
    ev.run_judge([current], {"q": sample()}, tmp_path)
    attempts = load_jsonl(tmp_path / "support_checks.jsonl")
    assert [a["status"] for a in attempts] == ["parse_error", "ok"]
    assert [len(a["calls"]) for a in attempts] == [2, 1]
    scored, = ev.apply_judgments([current], tmp_path)
    assert scored["evidence_supported"] is True and scored["first_judge_support"] is None


def test_first_judge_version_matches_existing_experiment():
    assert ev.judge_version() == "89bbc6edc5d22dd8"
