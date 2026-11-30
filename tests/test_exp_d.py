import json
from pathlib import Path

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


def test_resume_retries_failures_preserves_cost_and_checks_fingerprints(tmp_path):
    for file in ("config.json", "common/llm_client.py", "modules/audit.py", "data/prepared/audit_dev.jsonl"):
        dest = tmp_path / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / file).read_bytes())
    methods = []

    def judge(sample, answer, method):
        assert set(sample) == {"question", "id", "context", "evidence", "question_type"}
        methods.append(method)
        ok = len(methods) != 2
        return {"status": "ok" if ok else "parse_error", "is_error": False if ok else None,
                "calls": [{"input_tokens": 100, "output_tokens": 20, "cache_hit": False,
                           "model": "test", "latency_s": 1}]}

    exp_d.run("dev", limit=1, root=tmp_path, judge=judge)
    exp_d.run("dev", limit=1, root=tmp_path, judge=judge)
    exp_d.run("dev", limit=1, root=tmp_path, judge=judge)
    output = tmp_path / "results/D/dev/synthetic.jsonl"
    d0, d2 = load_jsonl(output)
    assert methods == ["D0_general", "D2_multi", "D2_multi"]
    assert d0["logical_calls"] == 1
    assert d2["status"] == "ok" and d2["api_calls"] == 2 and d2["input_tokens"] == 200
    assert d2["prior_attempts"][0]["status"] == "parse_error"

    path = tmp_path / "data/prepared/audit_dev.jsonl"
    rows = load_jsonl(path)
    rows[0]["candidate"]["answer"] += " CHANGED"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="stale"):
        exp_d.run("dev", limit=1, root=tmp_path, judge=judge)
    assert load_jsonl(output) == [d0, d2]
