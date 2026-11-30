import pytest

from modules import grounding


@pytest.fixture
def sample():
    passages = [
        {"id": "e0", "text": "Acme FY2022 revenue: USD 80 million."},
        {"id": "e1", "text": "Acme FY2023 revenue:\nUSD 100 million."},
    ]
    return {
        "id": "hidden_sample_id",
        "question": "How did Acme's revenue change from FY2022 to FY2023?",
        "context": "\n".join(f"[{p['id']}] {p['text']}" for p in passages),
        "evidence": passages,
        "question_type": "numerical",
        "gold_answer": "PRIVATE_REFERENCE",
        "condition": "PRIVATE_CONDITION",
    }


@pytest.fixture
def payload():
    return {
        "answer": "Revenue increased by 25%.",
        "abstain": False,
        "citations": ["e0", "e1"],
        "quotes": [
            {"id": "e0", "text": "FY2022 revenue: USD 80 million."},
            {"id": "e1", "text": "FY2023 revenue: USD 100 million."},
        ],
        "calculation": "(100 - 80) / 80 = 25%",
        "anchors": {"entity": "Acme", "period": "FY2022 and FY2023", "metric": "revenue", "unit": "%"},
    }


def mock_calls(monkeypatch, *responses):
    requests = []

    def call(system, user, *, json_mode):
        assert json_mode
        result = responses[len(requests)]
        requests.append(user)
        if isinstance(result, Exception):
            raise result
        return {"data": result, "model": "mock", "cache_hit": False, "request_id": str(len(requests))}

    monkeypatch.setattr(grounding, "call_llm", call)
    return requests


def test_cross_year_generation_with_audit_feedback(monkeypatch, sample, payload):
    requests = mock_calls(monkeypatch, payload)
    audit = {
        "checks": {"temporal": "fail", "entity": "pass", "numerical": "unknown"},
        "insufficient_evidence": False,
        "error_types": ["temporal"],
        "reason": "PRIVATE_AUDIT_TEXT",
        "calls": [{"raw": "PRIVATE_AUDIT_LOG"}],
    }
    answer = grounding.grounded_generate(sample, feedback=audit)
    assert answer["status"] == "ok" and answer["citation_valid"] is True
    assert answer["anchors"]["period"] == "FY2022 and FY2023"
    assert answer["calculation"] == payload["calculation"]
    assert [call["request_id"] for call in answer["calls"]] == ["1"]
    prompt = requests[0]
    assert sample["context"] in prompt
    assert '"temporal": "fail"' in prompt and '"numerical": "unknown"' in prompt
    assert sample["id"] not in prompt and "PRIVATE_" not in prompt


def test_strict_generates_without_anchors(monkeypatch, sample, payload):
    del payload["anchors"]
    requests = mock_calls(monkeypatch, payload)
    answer = grounding.strict_generate(sample)
    assert answer["citation_valid"] is True and answer["status"] == "ok"
    assert "anchors" not in answer and "anchors" not in requests[0]
    assert sample["context"] in requests[0]


def test_b2_lookup_exposes_verbatim_quote_to_controller(monkeypatch, sample, payload):
    sample.update(question="What was Acme's FY2023 revenue?", question_type="lookup")
    quote = {"id": "e1", "text": "Acme FY2023 revenue:\nUSD 100 million."}
    payload.update(
        answer="USD 100 million", citations=["e1"], quotes=[quote], calculation=None,
        anchors={"entity": "Acme", "period": "FY2023", "metric": "revenue", "unit": "USD million"},
    )
    mock_calls(monkeypatch, payload)
    answer = grounding.grounded_generate(sample)
    assert answer["status"] == "ok" and answer["citation_valid"] is True
    assert answer["quotes"] == [quote] and answer["citations"] == ["e1"]


def test_missing_evidence_returns_business_abstention(monkeypatch, sample, payload):
    sample.update(context="", evidence=[])
    payload.update(answer="INSUFFICIENT_EVIDENCE", abstain=True, citations=[], quotes=[], calculation=None)
    mock_calls(monkeypatch, payload)
    answer = grounding.grounded_generate(sample)
    assert answer["status"] == "ok" and answer["abstain"]
    assert answer["citation_valid"] is None


@pytest.mark.parametrize("citations,quotes", [
    ([], []),
    (["unknown"], [{"id": "unknown", "text": "USD 100 million."}]),
    (["e0", "e1"], [{"id": "e1", "text": "USD 100 million."}]),
    (["e0"], [{"id": "e1", "text": "USD 100 million."}]),
    (["e0"], [{"id": "e0", "text": "   "}]),
    (["e0"], [{"id": "e0", "text": "USD 100 million."}]),
    (["e1"], [{"id": "e1", "text": "usd 100 million."}]),
])
def test_invalid_citations_are_preserved_without_retry(monkeypatch, sample, payload, citations, quotes):
    payload.update(citations=citations, quotes=quotes)
    mock_calls(monkeypatch, payload)
    answer = grounding.grounded_generate(sample)
    assert answer["status"] == "ok" and answer["citation_valid"] is False
    assert (answer["citations"], answer["quotes"]) == (citations, quotes)
    assert len(answer["calls"]) == 1


def test_retry_preserves_failed_attempt_and_bypasses_cached_invalid_output(monkeypatch, sample, payload):
    incomplete = {**payload, "anchors": {"entity": "Acme"}}
    requests = mock_calls(monkeypatch, incomplete, payload)
    answer = grounding.grounded_generate(sample)
    assert answer["status"] == "ok"
    assert requests[0] != requests[1]
    assert [call["data"] for call in answer["calls"]] == [incomplete, payload]


def test_malformed_json_and_inconsistent_refusal_are_parse_failures(monkeypatch, sample, payload):
    mock_calls(monkeypatch, ValueError("Empty or truncated model output"), {**payload, "abstain": True})
    answer = grounding.grounded_generate(sample)
    assert answer["status"] == "parse_error" and not answer["abstain"]
    assert answer["citation_valid"] is None and len(answer["calls"]) == 2
    assert answer["calls"][0]["status"] == "parse_error"


def test_transport_failure_is_recorded_without_exposing_secrets(monkeypatch, sample):
    mock_calls(monkeypatch, RuntimeError("sensitive upstream error text"))
    answer = grounding.grounded_generate(sample)
    assert answer["status"] == "api_error" and not answer["abstain"]
    assert len(answer["calls"]) == 1 and answer["calls"][0]["status"] == "api_error"
    assert "sensitive" not in str(answer)
