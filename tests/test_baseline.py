from modules.baseline import generate


def test_context_prompt_does_not_receive_gold_fields(monkeypatch):
    captured = {}

    def fake_call(system, user, json_mode=True):
        captured["user"] = user
        return {
            "data": {
                "answer": "303",
                "abstain": False,
                "citations": ["e0"],
                "quotes": [{"id": "e0", "text": "Accounts payable 303"}],
            },
            "model": "mock",
            "input_tokens": 10,
            "output_tokens": 5,
            "latency_s": 0.1,
            "cache_hit": False,
        }

    monkeypatch.setattr("modules.baseline.call_llm", fake_call)
    sample = {
        "id": "fb_test",
        "question": "What is accounts payable?",
        "context": "[e0] Accounts payable 303",
        "evidence": [{"id": "e0", "text": "Accounts payable 303", "source": "doc", "page": 1}],
        "question_type": "lookup",
        "gold_answer": "SECRET_GOLD_303000000",
        "gold_numeric": {"value": 303000000, "unit": "USD"},
        "condition": "clean",
        "parent_id": "fb_test",
    }
    answer = generate(sample, method="A1_context")
    assert "SECRET_GOLD_303000000" not in captured["user"]
    assert "<context>" in captured["user"]
    assert answer["status"] == "ok"
    assert answer["calls"]


def test_invalid_json_is_parse_error_after_one_retry(monkeypatch):
    calls = {"n": 0}

    def fake_call(system, user, json_mode=True):
        calls["n"] += 1
        return {"data": {"answer": 1}, "model": "mock", "cache_hit": False}

    monkeypatch.setattr("modules.baseline.call_llm", fake_call)
    answer = generate(
        {
            "id": "x",
            "question": "Q",
            "context": "",
            "evidence": [],
            "question_type": "lookup",
        },
        method="context",
    )
    assert answer["status"] == "parse_error"
    assert calls["n"] == 2
    assert len(answer["calls"]) == 2
