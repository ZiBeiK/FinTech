import pytest

from experiments.score_b import score_answer


def sample(question, gold, unit=None):
    return {"question": question, "gold_answer": str(gold),
            "gold_numeric": {"value": gold, "unit": unit} if unit else None}


@pytest.mark.parametrize("prediction,expected", [
    ("303", True),
    ("0.303 billion USD", True),
    ("$303 million", True),
    ("303,000,000 dollars", True),
    ("303 dollars", False),
    ("EUR 303 million", False),
    ("-303m", False),
    ("303,000,000", False),  # bare numbers inherit the requested millions
    ("$303", None),         # the symbol alone does not identify the scale
    ("303 million shares", None),
    ("303 million minus fees leaves 100 million", None),
])
def test_usd_scale_and_currency(prediction, expected):
    record = sample("What was revenue in USD millions?", 303_000_000, "USD")
    assert score_answer(record, prediction) is expected


@pytest.mark.parametrize("prediction,expected", [
    ("2.84%", True),
    ("2.75%", True),  # decimal half-up
    ("2.85%", False),
    ("−2.8%", False),
    ("0.028 ratio", True),
    ("2.8", True),
    ("0.028", False),
    ("2.8 pp", False),
    ("2.8% was the operand; the answer is 1.5%.", None),
])
def test_round_percent_in_display_unit(prediction, expected):
    record = sample("What was the % margin? Round your answer to one decimal place.", 0.028, "ratio")
    assert score_answer(record, prediction) is expected


def test_decimal_places_are_inferred_only_from_explicit_question():
    record = sample("What was the return ratio?", 0.04, "ratio")
    assert score_answer(record, "0.036") is False
    record["question"] += " Round your answer to two decimal places."
    assert score_answer(record, "0.036") is True
    record = sample("What was revenue in USD millions? Round to the nearest whole number.", 3e6, "USD")
    assert score_answer(record, "$2.65 million") is True


def test_canonical_tolerance():
    record = sample("What was the return ratio?", 0.2, "ratio")
    assert score_answer(record, "20.09%") is True
    assert score_answer(record, "20.2%") is False


@pytest.mark.parametrize("value", ["(1.2 million)", "−$1.2m", "USD -1,200,000", "-1.2"])
def test_negative_amount(value):
    record = sample("State the loss in USD millions.", -1_200_000, "USD")
    assert score_answer(record, value) is True
    assert score_answer(record, "--1.2") is None
    assert score_answer(sample("What was the loss in dollars?", -1200000, "USD"), "$-1,200,000") is True


def test_points_are_distinct_from_percent_change():
    record = sample("How many percentage points did the rate change?", -0.5, "percentage_point")
    assert score_answer(record, "-0.5 percentage points") is True
    assert score_answer(record, "-50 bps") is True
    assert score_answer(record, "-0.5%") is False
    other = sample("How many basis points?", 125, "basis_point")
    assert score_answer(other, "1.25 pp") is True


def test_days_and_null_gold():
    record = sample("What was the cash conversion cycle?", -3.7)
    assert score_answer(record, "−3.7 days") is True
    assert score_answer(record, "(3.7)") is True
    assert score_answer(record, "3.7 days") is False
    assert score_answer(record, "-3.7%") is False
    assert score_answer(sample("Is liquidity healthy?", "No, the ratio was 0.54."), "0.54") is None
    assert score_answer(sample("Report the length.", 2), "2 weeks") is None
    assert score_answer(sample("If costs are missing, state 0.", "0"), "0") is True
