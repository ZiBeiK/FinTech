import csv
from copy import deepcopy
from shutil import copyfile

import pytest

from common.io_utils import ROOT, append_jsonl, load_jsonl
from experiments import analyze_d
from modules.audit import DIMENSIONS, predict_error, risk_score


def data(cohort="synthetic"):
    gold_types = [["entity", "evidence"], ["numerical"], [], [], ["unit"]]
    examples = []
    rows = []
    for i, types in enumerate(gold_types):
        sample = {"id": str(i) if cohort == "synthetic" else f"natural_{i}",
                  "split": "test", "parent_id": f"parent{i}", "question": "What was profit?",
                  "context": "[e0] Profit was 1.", "evidence": [{"id": "e0", "text": "Profit was 1."}],
                  "question_type": "numerical",
                  "is_error": bool(types), "error_types": types, "candidate": {"abstain": False}}
        examples.append(sample)
        for method in analyze_d.METHODS:
            audit = dict(status="ok")
            if method == analyze_d.GENERAL:
                audit["is_error"] = i in (1, 2)
                if i == 4:
                    audit = {"status": "api_error"}
            else:
                checks = dict.fromkeys(DIMENSIONS, "pass")
                checks["evidence"] = "fail" if i == 0 else "na"
                checks["unit"] = "unknown" if i == 0 else "pass"
                insufficient = i == 4
                audit.update(checks=checks, risk=risk_score(checks), insufficient_evidence=insufficient,
                             error_types=["evidence", "entity"] if i == 0 else [],
                             is_error=predict_error(checks, insufficient, False))
                if i == 3:
                    audit = {"status": "parse_error"}
            rows.append({**sample, "method": method, "cohort": cohort, "audit": audit, "status": audit["status"]})
    return examples, rows


def test_paired_metrics_costs_multilabel_and_leave_one_out():
    samples, rows = data()
    tables = analyze_d.summarize(samples, rows, "synthetic", "test")
    by_scope = {(r["scope"], r["method"]): r for r in tables["summary"]}
    d0 = by_scope["paired", "D0_general"]
    assert (d0["n_expected"], d0["n_available"], d0["n_technical"], d0["n_paired"]) == (5, 4, 1, 3)
    assert (d0["tp"], d0["fp"], d0["tn"], d0["fn"], d0["f1"]) == (1, 1, 0, 1, .5)
    assert d0["run_input_tokens"] is None and d0["run_n_missing_token_usage"] == 5
    assert by_scope["available", "D2_multi"]["recall"] == 2 / 3
    assert by_scope["paired", "D2_multi"]["precision"] == 1
    cells = {(r["error_type"], r["dimension"]): r for r in tables["dimension_heatmap"]}
    assert cells["entity", "evidence"]["fail_rate"] == cells["evidence", "evidence"]["fail_rate"] == 1
    assert cells["entity", "unit"]["n_unknown"] == cells["numerical", "evidence"]["n_na"] == 1
    tags = {(r["true_type"], r["reported_type"]): r for r in tables["type_confusion"]}
    assert tags["entity", "evidence"]["cooccurrences"] == tags["evidence", "entity"]["cooccurrences"] == 1
    ablations = {r["omitted_dimension"]: r for r in tables["ablation"]}
    assert ablations["none"]["n"] == 4 and ablations["evidence"]["tp"] == 1
    scores = {(r["id"], r["omitted_dimension"]): r for r in tables["risk_scores"]}
    assert scores["0", "none"]["risk"] == .3
    assert scores["0", "evidence"]["risk"] == .125 and not scores["0", "evidence"]["predicted_error"]
    assert all(scores["4", dim]["predicted_error"] for dim in DIMENSIONS)


@pytest.mark.parametrize("defect", ["duplicate", "missing", "wrong_label", "stale_rule"])
def test_reject_unpaired_or_inconsistent_results(defect):
    samples, source = data()
    rows = deepcopy(source)
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "missing":
        rows.pop()
    elif defect == "wrong_label":
        rows[0]["error_types"] = ["unit"]
    else:
        rows[1]["audit"]["risk"] = 1.0
    with pytest.raises(ValueError):
        analyze_d.summarize(samples, rows, "synthetic", "test")


def test_all_failures_give_empty_metrics_and_no_fabricated_risk():
    samples, rows = data()
    for row in rows:
        row.update(status="api_error", audit={"status": "api_error"})
    tables = analyze_d.summarize(samples, rows, "synthetic", "test")
    assert all(r["n"] == 0 and r["f1"] is None for r in tables["summary"])
    assert all(r["mean_risk"] is None for r in tables["ablation"])
    assert not tables["risk_scores"]


def test_finish_both_cohorts_before_publishing_required_figures(tmp_path):
    for filename in ("config.json", "common/llm_client.py", "modules/audit.py"):
        target = tmp_path / filename
        target.parent.mkdir(exist_ok=True)
        copyfile(ROOT / filename, target)
    for cohort in ("synthetic", "natural"):
        samples, rows = data(cohort)
        file = "audit_test.jsonl" if cohort == "synthetic" else "audit_natural_test.jsonl"
        for sample in samples:
            append_jsonl(tmp_path / "data" / "prepared" / file, sample)
        path = tmp_path / "results" / "D" / "test" / f"{cohort}.jsonl"
        for r in rows:
            r.update(input_hash=analyze_d.input_digest(r), config_hash=analyze_d.version(tmp_path, r["method"]))
            append_jsonl(path, r)
        if cohort == "synthetic":
            with pytest.raises(ValueError, match="Missing"):
                analyze_d.analyze(root=tmp_path)
            assert not (tmp_path / "figures").exists()
            assert not (tmp_path / "results/D/D2_multi.jsonl").exists()
    summary = analyze_d.analyze(root=tmp_path)
    with summary.open() as f:
        records = list(csv.DictReader(f))
    assert {r["cohort"] for r in records} == {"synthetic", "natural"}
    assert len(records) == 8
    for path in ("D1_detection_f1.png", "D2_error_type_heatmap.png"):
        assert (tmp_path / "figures" / path).read_bytes().startswith(b"\x89PNG")
    delivery = tmp_path / "results/D"
    assert summary.read_bytes() == (delivery / "summary.csv").read_bytes()
    for method in analyze_d.METHODS:
        exported = load_jsonl(delivery / f"{method}.jsonl")
        assert len(exported) == len({r["id"] for r in exported}) == 10
        assert {r["method"] for r in exported} == {method}
        for r in exported:
            source = next(raw for raw in load_jsonl(tmp_path / r["raw_results_file"])
                          if raw["id"] == r["id"] and raw["method"] == method)
            assert r["reference_is_error"] == source["is_error"]
            assert r["predicted_error"] is source["audit"].get("is_error")
            if r["status"] != "ok":
                assert r["correct"] is None and not r["paired_valid"]
    before = (delivery / "D2_multi.jsonl").read_bytes()
    assert analyze_d.analyze(root=tmp_path, frozen=True) == delivery / "test/frozen/summary.csv"
    analyze_d.analyze(cohort="natural", root=tmp_path)
    assert before == (delivery / "D2_multi.jsonl").read_bytes()


def test_review_changes_reference_without_changing_judges_or_source_inputs():
    samples, rows = data()
    reviews = [dict(id=s["id"], split="test", cohort="synthetic", input_hash=analyze_d.input_digest(s),
                    source_is_error=s["is_error"], source_error_types=s["error_types"],
                    is_error=s["is_error"], error_types=s["error_types"], verdict="accept", reviewer="Reviewer")
               for s in samples]
    reviews[0].update(is_error=False, error_types=[], verdict="correct", review_note="Both cited facts match.")
    reviews[0]["reviewer_kind"] = "codex"
    tables = analyze_d.summarize(samples, rows, "synthetic", "test", reviews=reviews)
    d2 = next(r for r in tables["summary"] if r["method"] == analyze_d.MULTI and r["scope"] == "paired")
    assert d2["label_source"] == "reviewed" and d2["n_human_confirmed"] == 4 and d2["n_codex_reviewed"] == 1
    assert (d2["tp"], d2["fp"], d2["fn"], d2["tn"]) == (0, 1, 1, 1)
    corrected = next(r for r in tables["method_rows"] if r["id"] == "0" and r["method"] == analyze_d.MULTI)
    assert corrected["frozen_is_error"] and not corrected["reference_is_error"] and corrected["predicted_error"]
    assert corrected["frozen_error_types"] == ["entity", "evidence"] and corrected["reference_error_types"] == []
    assert samples[0]["is_error"] is rows[0]["is_error"] is True
    with pytest.raises(ValueError, match="Missing"):
        analyze_d.summarize(samples, rows, "synthetic", "test", reviews=reviews[1:])
    reviews[0]["input_hash"] = "outdated"
    with pytest.raises(ValueError, match="Inconsistent reviewed"):
        analyze_d.summarize(samples, rows, "synthetic", "test", reviews=reviews)
