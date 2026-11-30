import csv
import json

import pytest

from scripts import review_audit as review


@pytest.fixture
def items():
    return {"case": {"suite": "natural_test", "id": "case", "parent_id": "fb1",
                     "question": "FY2022 revenue?", "document": "[e0] Report (USD millions)\nRevenue, 23",
                     "candidate": '{"answer":"23"}', "proposed_is_error": "true",
                     "proposed_error_types": "unit", "label_basis": "Provisional note", "input_hash": "hash"}}


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=review.COLUMNS)
        writer.writeheader()
        writer.writerows({"reviewer_kind": "human", **row} for row in rows)


def test_make_and_check_blank_then_correct(tmp_path, items):
    path = tmp_path / "queue.csv"
    review.make_sheet(path, items)
    with pytest.raises(FileExistsError):
        review.make_sheet(path, items)
    groups, labels = review.check_sheet(path, items)
    assert groups["natural_test"]["pending"] == 1 and not labels

    row = {**items["case"], "reviewer": "Test fixture", "verdict": "correct",
           "corrected_is_error": "FALSE", "review_note": "Unit inherited from question."}
    save(path, [row])
    groups, labels = review.check_sheet(path, items)
    assert groups["natural_test"]["correct"] == 1
    assert labels == [{"id": "case", "split": "test", "cohort": "natural", "source_is_error": True,
                       "source_error_types": ["unit"], "input_hash": "hash", "error_types": [],
                       "is_error": False, "verdict": "correct", "reviewer": "Test fixture",
                       "reviewer_kind": "human", "review_note": "Unit inherited from question."}]
    assert items["case"]["proposed_is_error"] == "true"


def test_accept_supports_excel_csv_roundtrip(tmp_path, items):
    path = tmp_path / "queue.csv"
    row = {**items["case"], "document": items["case"]["document"].replace("\n", "\r\n"),
           "proposed_is_error": "TRUE", "reviewer": "Test fixture", "verdict": "accept"}
    save(path, [row])
    groups, labels = review.check_sheet(path, items)
    assert groups["natural_test"]["accept"] == 1
    assert labels[0]["is_error"] is True and labels[0]["error_types"] == ["unit"]


def test_codex_review_requires_a_reason_and_keeps_delegated_signature(tmp_path, items):
    path = tmp_path / "sheet.csv"
    row = {**items["case"], "reviewer": "D成员自行核签", "reviewer_kind": "codex", "verdict": "accept"}
    save(path, [row])
    with pytest.raises(ValueError, match="逐条"):
        review.check_sheet(path, items)
    save(path, [{**row, "review_note": "The document reports millions and the candidate uses thousands."}])
    _, labels = review.check_sheet(path, items)
    assert (labels[0]["reviewer"], labels[0]["reviewer_kind"]) == ("D成员自行核签", "codex")


@pytest.mark.parametrize("edits", [
    {"id": "other"}, {"question": "Changed"}, {"input_hash": "old"}, {"reviewer": "", "verdict": "accept"},
    {"reviewer": "Test", "verdict": "accept", "corrected_is_error": "false"},
    {"reviewer": "Test", "verdict": "correct", "corrected_is_error": "true", "corrected_error_types": "NA",
     "review_note": "See evidence."},
    {"reviewer": "Test", "verdict": "correct", "corrected_is_error": "false", "corrected_error_types": "entity",
     "review_note": "See evidence."},
])
def test_malformed_decisions_and_stale_rows_rejected(tmp_path, items, edits):
    path = tmp_path / "queue.csv"
    save(path, [{**items["case"], **edits}])
    with pytest.raises(ValueError):
        review.check_sheet(path, items)


def test_completed_export_requires_all_rows_and_preserves_existing_files(tmp_path, items, monkeypatch):
    monkeypatch.setattr(review, "review_items", lambda: items)
    path, sidecar = tmp_path / "sheet.csv", tmp_path / "labels.jsonl"
    args = ["check", "--sheet", str(path), "--labels-out", str(sidecar)]
    review.make_sheet(path, items)
    assert review.main(args) == 1 and not sidecar.exists()
    save(path, [])
    with pytest.raises(ValueError):
        review.check_sheet(path, items)
    accepted = {**items["case"], "verdict": "accept", "reviewer": "Test fixture"}
    save(path, [accepted, accepted])
    with pytest.raises(ValueError):
        review.check_sheet(path, items)
    save(path, [accepted])
    assert review.main(args) == 0 and sidecar.is_file()
    with pytest.raises(SystemExit) as exc:
        review.main(args)
    assert exc.value.code == 2


def test_scoped_export_waits_only_for_selected_candidates(tmp_path, items, monkeypatch):
    synthetic = {**items["case"], "id": "syn", "suite": "synthetic_test"}
    dev = {**items["case"], "id": "dev", "suite": "synthetic_dev"}
    items.update(syn=synthetic, dev=dev)
    monkeypatch.setattr(review, "review_items", lambda: items)
    path = tmp_path / "queue.csv"
    args = ["check", "--sheet", str(path)]
    assert review.main(["make", "--sheet", str(path), "--suite", "natural_test"]) == 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        blank, = csv.DictReader(handle)
    assert blank["id"] == "case" and not blank["reviewer"] and not blank["verdict"]
    accepted = {"verdict": "accept", "reviewer": "Test fixture"}
    save(path, [{**items["case"], **accepted}, synthetic, dev])
    labels = tmp_path / "natural.jsonl"
    assert review.main(args + ["--suite", "natural_test", "--labels-out", str(labels)]) == 0
    assert json.loads(labels.read_text())["id"] == "case"
    assert review.main(args + ["--split", "test"]) == 1

    test_rows = [{**items["case"], **accepted}, {**synthetic, **accepted}]
    save(path, test_rows + [dev])
    assert review.main(args) == 1
    output = tmp_path / "test.jsonl"
    assert review.main(args + ["--split", "test", "--labels-out", str(output)]) == 0
    assert {json.loads(line)["id"] for line in output.read_text().splitlines()} == {"case", "syn"}
    # A sheet filtered to the selected split still has full requested coverage.
    save(path, test_rows)
    assert review.main(args + ["--split", "test"]) == 0
