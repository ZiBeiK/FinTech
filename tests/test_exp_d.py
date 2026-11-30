import json

import pytest

from common.io_utils import ROOT, load_jsonl
from experiments import exp_d
from scripts.build_natural_audit import build


def test_natural_snapshot_uses_original_candidates():
    rows = build()
    assert rows == load_jsonl(ROOT / "data/prepared/audit_natural_test.jsonl")
    assert len(rows) == len({row["parent_id"] for row in rows}) == 30
    assert any(row["is_error"] == row["verification"]["a_auto_correct"] for row in rows)
    assert all(row["verification"]["human_review"] == "pending" for row in rows)


@pytest.fixture
def audit_project(tmp_path):
    for file in ("config.json", "common/llm_client.py", "modules/audit.py", "data/prepared/audit_dev.jsonl"):
        dest = tmp_path / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / file).read_bytes())
    return tmp_path


def test_resume_retries_failures_preserves_cost_and_checks_fingerprints(audit_project):
    methods = []

    def judge(sample, answer, method):
        assert set(sample) == {"question", "id", "context", "evidence", "question_type"}
        methods.append(method)
        ok = len(methods) != 2
        return {"status": "ok" if ok else "parse_error", "is_error": False if ok else None,
                "calls": [{"input_tokens": 100, "output_tokens": 20, "cache_hit": False,
                           "model": "test", "latency_s": 1}]}

    for _ in range(3):
        exp_d.run("dev", limit=1, root=audit_project, judge=judge)
    output = audit_project / "results/D/dev/synthetic.jsonl"
    d0, d2 = load_jsonl(output)
    assert methods == ["D0_general", "D2_multi", "D2_multi"]
    assert d0["logical_calls"] == 1
    assert d2["status"] == "ok" and d2["api_calls"] == 2 and d2["input_tokens"] == 200
    assert d2["prior_attempts"][0]["status"] == "parse_error"
    journal = load_jsonl(output.with_suffix(".attempts.jsonl"))
    assert [r["status"] for r in journal] == ["ok", "parse_error", "ok"]

    path = audit_project / "data/prepared/audit_dev.jsonl"
    rows = load_jsonl(path)
    rows[0]["candidate"]["answer"] += " CHANGED"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="stale"):
        exp_d.run("dev", limit=1, root=audit_project, judge=judge)
    rows[0]["candidate"] = d0["candidate"]
    rows[0]["is_error"] = not d0["is_error"]
    rows[0]["error_types"] = ["unit"] if rows[0]["is_error"] else []
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Frozen labels changed"):
        exp_d.run("dev", limit=1, root=audit_project, judge=judge)
    assert methods == ["D0_general", "D2_multi", "D2_multi"]
    assert load_jsonl(output) == [d0, d2]


def test_resume_migrates_legacy_results_and_reuses_both_prompt_versions(audit_project, monkeypatch):
    output = audit_project / "results/D/dev/synthetic.jsonl"
    journal = output.with_suffix(".attempts.jsonl")
    legacy = load_jsonl(ROOT / "results/D/dev/synthetic.jsonl")[:2]
    exp_d.replace_results(output, legacy)
    original_bytes = output.read_bytes()
    calls = []

    def judge(sample, answer, method):
        calls.append(method)
        return {"status": "ok", "is_error": False, "calls": []}

    def run(method=None):
        exp_d.run("dev", method=method, limit=1, root=audit_project, judge=judge)

    run()
    assert not calls and not journal.exists() and output.read_bytes() == original_bytes
    original_prompt = exp_d.PROMPTS["D2_multi"]
    changed_prompt = original_prompt + "\nUpdated prompt."
    monkeypatch.setitem(exp_d.PROMPTS, "D2_multi", changed_prompt)
    run("D0_general")
    assert not calls and load_jsonl(output) == [legacy[0]]
    assert load_jsonl(journal) == legacy
    run("D2_multi")
    new_rows = load_jsonl(output)
    assert new_rows[1]["config_hash"] != legacy[1]["config_hash"]
    assert new_rows[1]["prior_attempts"] == [] and new_rows[1]["logical_calls"] == 0
    assert load_jsonl(journal) == [*legacy, new_rows[1]]

    monkeypatch.setitem(exp_d.PROMPTS, "D2_multi", original_prompt)
    run()
    assert load_jsonl(output) == legacy
    monkeypatch.setitem(exp_d.PROMPTS, "D2_multi", changed_prompt)
    run()
    assert load_jsonl(output) == new_rows and calls == ["D2_multi"]


def test_journal_recovers_snapshot_without_repeating_completed_audit(audit_project, monkeypatch):
    output = audit_project / "results/D/dev/synthetic.jsonl"
    journal = output.with_suffix(".attempts.jsonl")
    calls = []

    def judge(sample, answer, method):
        calls.append(method)
        return {"status": "ok", "is_error": False, "calls": []}

    def interrupted(path, rows):
        assert path == output and journal.is_file()
        raise RuntimeError("Interrupted after journal commit")

    with monkeypatch.context() as patch:
        patch.setattr(exp_d, "replace_results", interrupted)
        with pytest.raises(RuntimeError, match="after journal commit"):
            exp_d.run("dev", method="D0_general", limit=1, root=audit_project, judge=judge)
    committed = journal.read_bytes()
    with journal.open("ab") as stream:
        stream.write(b'{"id": "unfinished')
    assert not output.exists()
    exp_d.run("dev", method="D0_general", limit=1, root=audit_project, judge=judge)
    assert calls == ["D0_general"] and output.read_bytes() == journal.read_bytes() == committed
