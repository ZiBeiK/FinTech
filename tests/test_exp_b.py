import json
from collections import Counter

import pytest

from common.io_utils import append_jsonl, load_jsonl
from experiments import exp_b


def test_frozen_matrix_and_a_archive_match():
    test = exp_b.samples_for("test")
    dev = exp_b.samples_for("dev")
    assert {s["parent_id"] for s in dev}.isdisjoint(s["parent_id"] for s in test)
    assert Counter(s["condition"] for s in test) == {
        "clean": 52, "temporal": 20, "entity": 20, "unit": 20, "missing": 20
    }
    assert Counter(m for s in test for m in exp_b.methods_for(s)) == {
        "B0_context": 132, "B1_strict": 52, "B2_anchored": 132
    }
    config = json.loads((exp_b.ROOT / "config.json").read_text())
    archive = exp_b.archived_baselines(test, config)
    assert len(archive) == 112
    with pytest.raises(ValueError, match="metadata"):
        exp_b.archived_baselines(test, {**config, "model": "different-model"})


def test_reuse_imports_original_raw_evidence_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_b, "result_dir", lambda split: tmp_path)
    monkeypatch.setattr(exp_b, "generate_answer", lambda *_: pytest.fail("archive issued a request"))
    assert exp_b.run("test", reuse_only=True, limit=2) == 2
    assert exp_b.run("test", reuse_only=True, limit=2) == 0
    row = load_jsonl(tmp_path / "B0_context.jsonl")[0]
    raw = load_jsonl(exp_b.ROOT / exp_b.ARCHIVE_RAW)[0]
    assert row["id"] == raw["id"] and row["archive_cache_file"] == raw["cache_file"]
    assert row["raw_answer"]["citations"] == raw["citations"] and row["raw_answer"]["quotes"] == raw["quotes"]
    assert row["citation_present"] is True
    assert "calls" not in row["raw_answer"]
    assert row["logical_calls"] == 1 and row["api_calls"] == 0
    assert row["input_tokens"] > 0


def test_archive_migration_is_idempotent_and_preserves_paid_history(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_b, "result_dir", lambda split: tmp_path)
    monkeypatch.setattr(exp_b, "generate_answer", lambda *_: pytest.fail("unexpected paid call"))
    exp_b.run("test", reuse_only=True, limit=1)
    path = tmp_path / "B0_context.jsonl"
    original, = load_jsonl(path)
    legacy = dict(original, raw_answer=None, citation_valid=None, citation_present=None)
    for key in ("archive_raw_hash", "archive_raw_source", "archive_cache_file"):
        legacy.pop(key)
    paid = dict(original, id="missing-attempt", condition="missing", source="generation", api_calls=1)
    # Represent a real old B0 file with an archive import followed by a paid attempt.
    path.write_text(json.dumps(legacy) + "\n" + json.dumps(paid) + "\n")
    assert exp_b.run("test", reuse_only=True, limit=1) == 0
    assert load_jsonl(path) == [original, paid]
    content = path.read_bytes()
    assert exp_b.run("test", reuse_only=True, limit=1) == 0 and path.read_bytes() == content
    original["raw_answer"]["quotes"] = []
    append_jsonl(path, original)
    damaged = path.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        exp_b.run("test", reuse_only=True, limit=1)
    assert path.read_bytes() == damaged


def test_generation_receives_only_public_fields(monkeypatch):
    from modules import grounding

    sample = exp_b.samples_for("dev")[0]
    def strict(visible):
        assert set(visible) == {"id", "context", "evidence", "question", "question_type"}
        return {"answer": "test"}
    monkeypatch.setattr(grounding, "strict_generate", strict)
    assert exp_b.generate_answer(sample, "B1_strict")["answer"] == "test"


def test_baseline_provider_error_body_is_omitted_from_record(monkeypatch):
    answer = {"answer": "", "abstain": False, "status": "api_error", "calls": [],
              "error": "Error code: 401 - invalid credential 'sentinel-provider-secret'"}
    monkeypatch.setattr(exp_b, "generate_answer", lambda *_: answer)
    result = exp_b.generated_record(exp_b.samples_for("dev")[0], "B0_context")
    assert "sentinel-provider-secret" not in json.dumps(result)
    assert result["error"] == result["raw_answer"]["error"] == "A1 request failed (HTTP 401)"
    assert result["logical_calls"] == 1 and result["api_calls"] is None
    answer["error"] = "Expecting value: line 1 column 1 (char 0)"
    result = exp_b.generated_record(exp_b.samples_for("dev")[0], "B0_context")
    assert result["status"] == "parse_error" and result["logical_calls"] == 1


def test_resume_selects_same_debug_ids_and_keeps_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_b, "result_dir", lambda split: tmp_path / split)
    attempts = []
    def generate(sample, method):
        attempts.append(sample["id"])
        return {"status": "parse_error" if len(attempts) == 1 else "ok"}
    monkeypatch.setattr(exp_b, "generated_record", generate)
    assert exp_b.run("dev", "B1_strict", limit=2) == 2
    assert exp_b.run("dev", "B1_strict", limit=2) == 1
    assert attempts[0] == attempts[2] != attempts[1]
    assert exp_b.run("dev", "B1_strict", limit=2) == 0
    path = tmp_path / "dev" / "B1_strict.jsonl"
    rows = load_jsonl(path)
    assert len(rows) == 3
    append_jsonl(path, {**rows[-1], "status": "parse_error"})
    append_jsonl(path, {**rows[-1], "config_hash": "earlier-experiment"})
    active = exp_b.latest_rows("dev", "B1_strict")
    assert active[attempts[0]] == rows[-1]
    assert len(load_jsonl(path)) == 5
