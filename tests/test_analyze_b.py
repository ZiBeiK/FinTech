import csv
import struct

import pytest

from common.io_utils import append_jsonl, load_jsonl
from experiments import analyze_b, evaluate_b, exp_b


def row(sample_id="parent", method="B0_context", **fields):
    parent, _, condition = sample_id.partition("__")
    abstain = fields.get("abstain", False)
    prediction = "INSUFFICIENT_EVIDENCE" if abstain else "USD 1"
    text = "The revenue was USD 1."
    return {
        "id": sample_id, "parent_id": parent, "condition": condition or "clean",
        "question": "What was revenue in USD?", "gold_answer": "USD 1",
        "gold_numeric": {"value": 1, "unit": "USD"}, "answerable": condition != "missing",
        "evidence": [{"id": "e0", "text": text}], "prediction": prediction,
        "method": method, "split": "test", "config_hash": "current",
        "status": "ok", "abstain": False, "correct": True, "hallucination": None,
        "evidence_supported": True, "citation_present": True, "citation_valid": True,
        "input_tokens": 19, "output_tokens": 13, "logical_calls": 1, "api_calls": 1,
        "latency_s": 1.1, "elapsed_s": 1.3, "model": "fixture", "prompt_version": "test-only",
        "raw_answer": {"calls": [], "answer": prediction, "abstain": abstain, "status": fields.get("status", "ok"),
                       "citations": ["e0"], "quotes": [{"id": "e0", "text": text}]}, **fields,
    }


def test_unknown_grades_failures_and_abstentions_keep_denominators():
    stats = analyze_b.summarize([
        row(), row("declined", abstain=True, correct=False),
        row("unresolved", correct=None, citation_present=None, citation_valid=None, evidence_supported=None),
        row("failed", status="api_error", input_tokens=None),
        row("heldout__missing", abstain=True),
    ])
    assert stats["n"] == 5 and stats["accuracy_n"] == 4
    assert stats["accuracy"] is None and (stats["accuracy_lo"], stats["accuracy_hi"]) == (.25, .5)
    assert stats["evidence_support_n"] == 2 and stats["evidence_support_unknown"] == 1
    assert stats["citation_coverage"] is None and stats["citation_validity"] is None
    assert (stats["citation_validity_lo"], stats["citation_validity_hi"]) == (.5, 1.0)
    assert stats["incorrect_abstention"] == .25 and stats["justified_abstention"] == 1.0
    assert stats["n_technical_failure"] == 1 and stats["n_missing_tokens"] == 1
    assert stats["avg_tokens_known"] == 32 and stats["input_tokens"] is None


def test_paired_metrics_use_same_parent_and_same_variant():
    rows = []
    for method in ("B0_context", "B2_anchored"):
        is_anchored = method == "B2_anchored"
        rows += [row("unpaired", method, correct=False), row("parent", method),
                 row("parent__unit", method, correct=is_anchored)]
    stats = {(r["method"], r["condition"]): r for r in analyze_b.summarize_groups(rows)}
    before, after = stats["B0_context", "unit"], stats["B2_anchored", "unit"]
    assert before["paired_clean_accuracy"] == 1 and before["paired_clean_delta_pp"] == -100
    assert after["vs_b0_n"] == 1 and after["vs_b0_gains"] == 1 and after["vs_b0_delta_pp"] == 100


def test_support_comparison_uses_only_questions_both_methods_answered():
    rows = [row("kept", evidence_supported=False), row("kept", "B2_anchored"),
            row("declined", evidence_supported=True), row("declined", "B2_anchored", abstain=True)]
    comparison = next(r for r in analyze_b.summarize_groups(rows)
                      if r["method"] == "B2_anchored" and r["condition"] == "clean")
    assert comparison["common_answered_support_n"] == 1
    assert comparison["common_answered_b0_support"] == 0
    assert comparison["common_answered_support"] == 1


def test_stress_note_counts_references_and_identifies_exclusive_distractor_error():
    rows = []
    for method in ("B0_context", "B2_anchored"):
        rows.append(row("parent", method))
        for condition in analyze_b.STRESS:
            item = row("parent__" + condition, method)
            if condition == "entity" and method == "B2_anchored":
                item["correct"] = False
                item["raw_answer"].update(citations=["d0"], quotes=[{"id": "d0", "text": "Fictional Co USD 1."}],
                                          anchors={"entity": "Target Co"}, calculation="2 / 2 = 1")
            if condition == "entity" and method == "B0_context":
                item["abstain"] = True
            if condition == "unit" and method == "B2_anchored":
                item["raw_answer"]["citations"] = ["e0", "d0"]
            rows.append(item)
    lookup = {(s["method"], s["condition"]): s for s in analyze_b.summarize_groups(rows)}
    note = analyze_b._stress_note(rows, lookup)
    assert "B0 的 2 条实际作答中有 0 条" in note and "B2 的 3 条实际作答中有 2 条" in note
    assert "parent__entity" in note and "parent__unit" not in note
    assert "同题 B0 拒答" in note and "Fictional Co" in note and "2 / 2 = 1" in note


def test_case_notes_trace_a_gain_and_clean_refusal_without_embedding_long_output():
    rows = [row("first", correct=False), row("first", "B2_anchored", prediction="`\n" + "X" * 100),
            row("second"), row("second", "B2_anchored", abstain=True, correct=False)]
    note = analyze_b._case_notes(rows)
    assert "`first`" in note and "`second`" in note and "`e0`" in note
    assert "误拒答" in note and "判为错误" in note and "判为正确" in note
    assert "\n" not in note and "X" * 54 not in note


def test_only_complete_current_run_can_generate_300dpi_figures(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_b, "result_dir", lambda split: tmp_path)
    monkeypatch.setattr(exp_b, "method_digest", lambda method, split: "current")
    samples = [row("parent")] + [row(f"parent__{c}") for c in (*analyze_b.STRESS, "missing")]
    monkeypatch.setattr(exp_b, "samples_for", lambda split: samples)
    for s in samples:
        for method in exp_b.methods_for(s):
            result = row(s["id"], method, abstain=s["condition"] == "missing")
            if s["id"] == "parent" and method == "B0_context":
                result["archive_correct"] = False
            if s["condition"] == "entity" and method == "B0_context":
                result["prediction"] = result["raw_answer"]["answer"] = "USD 2"
            if s["id"] == "parent" and method == "B2_anchored":
                append_jsonl(tmp_path / f"{method}.jsonl", {**result, "status": "api_error"})
                append_jsonl(tmp_path / f"{method}.jsonl", {**result, "config_hash": "old"})
            else:
                append_jsonl(tmp_path / f"{method}.jsonl", result)
    # A missing question prevents report generation even when earlier outcomes exist.
    original = exp_b.samples_for
    monkeypatch.setattr(exp_b, "samples_for", lambda split: samples + [row("absent")])
    with pytest.raises(ValueError, match="不完整"):
        analyze_b.load_current_rows("test")
    assert not (tmp_path / "summary.csv").exists()
    monkeypatch.setattr(exp_b, "samples_for", original)
    append_jsonl(tmp_path / "B2_anchored.jsonl", row("parent", "B2_anchored", api_calls=0, correct=False))
    effective = analyze_b.load_current_rows("test")
    selected = next(r for r in effective if r["method"] == "B2_anchored" and r["id"] == "parent")
    assert (selected["status"], selected["n_attempts"], selected["all_attempts_api_calls"]) == ("ok", 2, 1)
    assert selected["correct"] is True  # Rescore raw generation under the current rules.
    monkeypatch.setattr(analyze_b, "ROOT", tmp_path)
    case = next(r for r in effective if r["method"] == "B0_context" and r["condition"] == "entity")
    key = evaluate_b.review_id(case)
    receipt = {"review_id": key, "status": "ok", "calls": [{"input_tokens": 15, "output_tokens": 1}]}
    append_jsonl(tmp_path / "judge.jsonl", {**receipt, "version": evaluate_b.judge_version(),
                 "labels": {"correct": False, "evidence_supported": True, "hallucination": None, "reason": "Cited."}})
    append_jsonl(tmp_path / "support_checks.jsonl", {**receipt, "version": evaluate_b.support_version(),
                 "labels": {"evidence_supported": False, "reason": "Wrong conclusion."}})
    assert analyze_b.analyze() == tmp_path / "summary.csv"
    scored = load_jsonl(tmp_path / "scored.jsonl")
    assert len(scored) == len(effective)
    checked = next(r for r in scored if r["review_id"] == key)
    assert checked["grade_source"] == "support_check"
    assert checked["first_judge_support"] is True and checked["evidence_supported"] is False
    with (tmp_path / "summary.csv").open(encoding="utf-8") as handle:
        entity = next(r for r in csv.DictReader(handle) if r["method"] == "B0_context" and r["condition"] == "entity")
    assert entity["judge_calls"] == entity["support_check_calls"] == "1"
    assert entity["judge_known_tokens"] == entity["support_check_known_tokens"] == "16"
    for name in ("B1_method_comparison.png", "B2_robustness.png"):
        data = (tmp_path / "figures" / name).read_bytes()
        phys = data.index(b"pHYs") + 4
        assert struct.unpack(">IIB", data[phys:phys + 9]) == (11811, 11811, 1)  # 300 dpi
    report = (tmp_path / "B_实验总结.md").read_text(encoding="utf-8")
    assert "语义证据支持率" in report
    assert "历史正确率为 0.0%" in report and "重评为 100.0%" in report
    assert "只看两者均作答的 1 题" in report and "RQ2" in report
    assert "初评 1 次调用" in report and "证据支持二评 1 次调用" in report
