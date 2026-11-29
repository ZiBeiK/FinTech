from common.evaluator import evaluate


def test_usd_accepts_reported_millions_and_absolute_dollars():
    sample = {
        "answerable": True,
        "gold_answer": "$303.00",
        "gold_numeric": {"value": 303_000_000, "unit": "USD"},
        "evidence": [{"id": "e0", "text": "Accounts payable 303"}],
    }
    short = evaluate(sample, {"answer": "303", "abstain": False, "status": "ok", "citations": ["e0"], "quotes": []})
    absolute = evaluate(sample, {"answer": "303000000", "abstain": False, "status": "ok", "citations": ["e0"], "quotes": []})
    wrong = evaluate(sample, {"answer": "400", "abstain": False, "status": "ok", "citations": ["e0"], "quotes": []})
    assert short["correct"] is True
    assert absolute["correct"] is True
    assert wrong["correct"] is False
    assert wrong["hallucination"] is True


def test_percent_converts_to_ratio_and_missing_requires_abstention():
    ratio = evaluate(
        {
            "answerable": True,
            "gold_answer": "7.9%",
            "gold_numeric": {"value": 0.079, "unit": "ratio"},
            "evidence": [{"id": "e0", "text": "capex ratio"}],
        },
        {"answer": "0.079", "abstain": False, "status": "ok", "citations": ["e0"], "quotes": []},
    )
    missing = evaluate(
        {"answerable": False, "gold_answer": "7.9%", "evidence": []},
        {"answer": "7.9%", "abstain": False, "status": "ok", "citations": [], "quotes": []},
    )
    refused = evaluate(
        {"answerable": False, "gold_answer": "7.9%", "evidence": []},
        {"answer": "INSUFFICIENT_EVIDENCE", "abstain": True, "status": "ok", "citations": [], "quotes": []},
    )
    failed = evaluate(
        {"answerable": True, "gold_answer": "7.9%", "evidence": []},
        {"answer": "", "abstain": False, "status": "api_error", "citations": [], "quotes": []},
    )
    assert ratio["correct"] is True
    assert missing["correct"] is False and missing["hallucination"] is True
    assert refused["correct"] is True and refused["hallucination"] is False
    assert failed["correct"] is False and failed["hallucination"] is None


def test_correct_calculation_inside_a_sentence_counts():
    sample = {
        "answerable": True,
        "question": "What is the FY2015 D&A margin? Answer in units of percents and round to one decimal place.",
        "gold_answer": "4.2%",
        "gold_numeric": {"value": 0.042, "unit": "ratio"},
        "evidence": [{"id": "e0", "text": "depreciation 167"}],
    }
    result = evaluate(
        sample,
        {
            "answer": "FY2015 D&A margin = 167 / 3,991 = 4.18%",
            "abstain": False,
            "status": "ok",
            "citations": ["e0"],
            "quotes": [],
        },
    )
    wrong = evaluate(
        sample,
        {
            "answer": "The margin is 11.5%.",
            "abstain": False,
            "status": "ok",
            "citations": ["e0"],
            "quotes": [],
        },
    )
    assert result["correct"] is True
    assert wrong["correct"] is False


def test_text_without_exact_match_waits_for_human_review():
    result = evaluate(
        {"answerable": True, "gold_answer": "Data Center", "gold_numeric": None, "evidence": [{"id": "e0", "text": "segment"}]},
        {"answer": "The data center segment.", "abstain": False, "status": "ok", "citations": ["e0"], "quotes": []},
    )
    assert result["correct"] is None
    assert result["needs_human"] is True
