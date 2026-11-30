import copy
import json
from collections import Counter, defaultdict

import pytest

from common.io_utils import ROOT, load_jsonl
from scripts.build_audit_data import CATEGORIES, build_splits, make_pair


def test_snapshots_match_source_pairs_and_use_identical_citations():
    splits = build_splits()
    parents_by_split = []
    for split, per_category in (("dev", 1), ("test", 10)):
        rows = splits[split]
        assert rows == load_jsonl(ROOT / "data" / "prepared" / f"audit_{split}.jsonl")
        assert len({r["id"] for r in rows}) == len(rows)
        by_parent = defaultdict(list)
        for row in rows:
            by_parent[row["parent_id"]].append(row)
        parents_by_split.append(set(by_parent))
        labels = Counter()
        for pair in by_parent.values():
            good, bad = sorted(pair, key=lambda r: r["is_error"])
            assert good["error_types"] == [] and not good["is_error"]
            assert bad["is_error"] and len(bad["error_types"]) == 1
            labels.update(bad["error_types"])
            good_answer, bad_answer = (r["candidate"].copy() for r in (good, bad))
            assert good_answer.pop("answer") != bad_answer.pop("answer")
            assert good_answer == bad_answer
            evidence = {e["id"]: e["text"] for e in good["evidence"]}
            assert all(q["text"] in evidence[q["id"]] for q in good_answer["quotes"])
        assert labels == {kind: per_category for kind in CATEGORIES}
    assert parents_by_split[0].isdisjoint(parents_by_split[1])


def test_human_review_only_applies_to_exact_evidence_candidate_and_label():
    metadata = json.loads((ROOT / "data" / "audit_pairs.json").read_text())
    parent = next(p for p in load_jsonl(ROOT / "data" / "prepared" / "financebench_dev.jsonl")
                  if p["id"] in metadata["pairs"])
    spec = copy.deepcopy(metadata["pairs"][parent["id"]])
    good, bad = make_pair(parent, spec)
    key = good["verification"]["review_key"]
    spec["human_reviews"] = {key: {"reviewer": "Test fixture", "date": "2025-01-01",
                                  "is_error": False, "error_types": []}}
    confirmed_good, unchanged_bad = make_pair(parent, spec)
    assert confirmed_good["verification"]["human_review"] == "confirmed"
    assert unchanged_bad == bad
    spec["human_reviews"][key]["is_error"] = True
    with pytest.raises(ValueError, match="Disputed labels"):
        make_pair(parent, spec)
    spec["template"] = "Answer: " + spec["template"]
    assert make_pair(parent, spec)[0]["verification"]["human_review"] == "pending"
