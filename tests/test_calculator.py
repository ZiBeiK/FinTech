import json
import unittest
from decimal import Decimal
from unittest.mock import patch

from modules.calculator import execute_program, format_result, numerical_verify


def plan_for(op, left, right):
    return {
        "operands": {"a": {"value": left}, "b": {"value": right}},
        "operations": [{"op": op, "args": ["a", "b"]}],
    }


def growth_fixture():
    sample = {
        "question": "What was the percentage increase in revenue from FY2022 to FY2023?",
        "context": "[e0] FY2022 revenue was USD 80 million. [e1] FY2023 revenue was USD 100 million.",
        "evidence": [
            {"id": "e0", "text": "FY2022 revenue was USD 80 million."},
            {"id": "e1", "text": "FY2023 revenue was USD 100 million."},
        ],
        "gold_answer": "private reference",
        "gold_program": "private program",
        "answerable": True,
    }
    plan = {
        "operands": {
            "old": {"value": 80, "unit": "USD_million", "evidence_id": "e0", "raw": "80"},
            "new": {"value": 100, "unit": "USD_million", "evidence_id": "e1", "raw": "100"},
        },
        "operations": [
            {"op": "subtract", "args": ["new", "old"]},
            {"op": "divide", "args": ["#0", "old"]},
        ],
        "result_unit": "ratio",
        "citations": ["e0", "e1"],
        "abstain": False,
    }
    return sample, plan


class ArithmeticTests(unittest.TestCase):
    def test_supported_operations(self):
        for op, expected in (("add", 10), ("subtract", 6), ("multiply", 16), ("divide", 4)):
            with self.subTest(op=op):
                self.assertEqual(execute_program(plan_for(op, 8, 2)), Decimal(expected))

    def test_growth_and_percentage_points(self):
        _, plan = growth_fixture()
        growth = execute_program(plan)
        self.assertEqual(growth, Decimal("0.25"))
        self.assertEqual(format_result(growth, "ratio", output_format="percent"), "25%")
        self.assertEqual(format_result(growth, "ratio", output_format="decimal"), "0.25")
        self.assertEqual(format_result(Decimal("25"), "percent"), "25%")
        difference = execute_program(plan_for("subtract", "12", "12.5"))
        self.assertEqual(format_result(difference, "percentage_point"), "-0.5 percentage points")

    def test_currency_scaling(self):
        plan = plan_for("add", "1.2", 120)
        plan["operands"]["a"].update(unit="USD_billion", calculation_unit="USD_million")
        plan["operands"]["b"].update(unit="USD_million")
        self.assertEqual(format_result(execute_program(plan), "USD_million"), "USD 1320 million")
        self.assertEqual(format_result(Decimal("1.2"), "USD_billion"), "USD 1.2 billion")
        del plan["operands"]["a"]["calculation_unit"]
        with self.assertRaisesRegex(ValueError, "same unit"):
            execute_program(plan)
        plan["operands"]["a"]["calculation_unit"] = "EUR_million"
        with self.assertRaisesRegex(ValueError, "same currency"):
            execute_program(plan)

    def test_trillion_currency_scaling(self):
        plan = plan_for("add", "1.2", 300)
        operands = plan["operands"]
        operands["a"].update(unit="USD_trillion", calculation_unit="USD_billion")
        operands["b"].update(unit="USD_billion")
        result = execute_program(plan)
        self.assertEqual(format_result(result, "USD_billion"), "USD 1500 billion")

        del operands["a"]["calculation_unit"]
        operands["b"]["calculation_unit"] = "USD_trillion"
        result = execute_program(plan)
        self.assertEqual(format_result(result, "USD_trillion"), "USD 1.5 trillion")

    def test_rounding_and_unknown_output_unit(self):
        self.assertEqual(format_result(Decimal("12.456"), "percent", decimal_places=2), "12.46%")
        with self.assertRaisesRegex(ValueError, "Unsupported result unit"):
            format_result(Decimal("1"), "mystery")

    def test_invalid_execution(self):
        references = plan_for("add", 1, 2)
        references["operations"][0]["args"][0] = "#0"
        for plan, error in (
            (plan_for("divide", 1, 0), "Division by zero"),
            (plan_for("pow", 1, 2), "Unsupported operation"),
            (references, "Invalid reference"),
            (plan_for("add", "NaN", 1), "Expected a finite number"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                execute_program(plan)


class InterfaceTests(unittest.TestCase):
    @patch("modules.calculator._call_llm")
    def test_corrects_initial_answer_and_preserves_call(self, call):
        sample, plan = growth_fixture()
        call.return_value = {"data": plan, "input_tokens": 42, "cache_hit": False}
        revised = numerical_verify(sample, {"answer": "20%", "calls": [{"request_id": "initial"}]})
        self.assertEqual(revised["status"], "ok")
        self.assertFalse(revised["abstain"])
        self.assertEqual(revised["answer"], "25%")
        self.assertEqual(revised["citations"], ["e0", "e1"])
        self.assertEqual(revised["quotes"], sample["evidence"])
        self.assertEqual(revised["calculation"]["step_results"], ["20", "0.25"])
        self.assertEqual(revised["calls"], [call.return_value])
        system, user = call.call_args.args
        self.assertIn("JSON", system)
        self.assertEqual(
            set(json.loads(user)), {"question", "context", "evidence", "initial_answer_to_check"}
        )
        self.assertEqual(json.loads(user)["initial_answer_to_check"], "20%")
        json.dumps(revised)

    @patch("modules.calculator._call_llm")
    def test_valid_refusal(self, call):
        sample, _ = growth_fixture()
        call.return_value = {"data": {"abstain": True}}
        revised = numerical_verify(sample, None)
        self.assertEqual(revised["status"], "ok")
        self.assertTrue(revised["abstain"])
        self.assertEqual(revised["answer"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(revised["calls"], [call.return_value])

    @patch("modules.calculator._call_llm")
    def test_api_or_response_failure(self, call):
        sample, _ = growth_fixture()
        for error, status in (
            (TimeoutError(), "api_error"),
            (json.JSONDecodeError("Bad JSON", "{", 0), "parse_error"),
        ):
            call.side_effect = error
            revised = numerical_verify(sample, None)
            self.assertEqual(revised["status"], status)
            self.assertFalse(revised["abstain"])
            self.assertEqual(revised["calls"], [])

    @patch("modules.calculator._call_llm")
    def test_plan_failure_preserves_call(self, call):
        sample, plan = growth_fixture()
        broken_operation = {"op": "divide", "args": ["#0", 0]}
        for data, status in (
            ({"abstain": False}, "parse_error"),
            ({**plan, "citations": ["unknown"]}, "parse_error"),
            ({**plan, "operations": [plan["operations"][0], broken_operation]}, "tool_error"),
        ):
            with self.subTest(status=status):
                call.return_value = {"data": data, "request_id": "mock"}
                revised = numerical_verify(sample, None)
                self.assertEqual(revised["status"], status)
                self.assertFalse(revised["abstain"])
                self.assertEqual(revised["calls"], [call.return_value])
