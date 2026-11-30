"""Freeze D's synthetic FinanceBench pairs. Run python -m scripts.build_audit_data [--check].

Curated edits, rationale and excerpts live in data/audit_pairs.json. To sign off a
candidate after reading the filing, add a human_reviews entry to that parent's
spec, keyed by the review_key printed in the frozen record. Its fields are reviewer
(name), date (YYYY-MM-DD), is_error (bool) and error_types (list). Resolve disputed
labels in the pair spec before rebuilding. An edit to evidence, answer or labels
changes the review key and invalidates the previous confirmation.
"""

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import random
import re

from common.io_utils import ROOT, load_jsonl
from modules.grounding import validate_citations


CATEGORIES = ("entity", "temporal", "numerical", "unit", "evidence")


def exact_quote(evidence, excerpt):
    """Recover original whitespace from an editor-readable verbatim substring."""
    words = excerpt["text"].split()
    if not words:
        raise ValueError("Empty quote")
    pattern = r"\s+".join(re.escape(word) for word in words)
    match = re.search(pattern, evidence[excerpt["id"]])
    if not match:
        raise ValueError(f"Excerpt not found in {excerpt['id']}: {excerpt['text']}")
    return {"id": excerpt["id"], "text": match.group()}


def verify_row(parent, spec, candidate, is_error, error_types):
    digest_input = [parent["id"], parent["question"], parent["context"], parent["evidence"],
                    parent["gold_answer"], candidate, is_error, error_types, spec["evidence_basis"]]
    canonical = json.dumps(digest_input, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    key = hashlib.sha256(canonical.encode()).hexdigest()
    verification = {
        "basis": "Prepared FinanceBench official answer and independent evidence-based curator review",
        "reviewer": "Codex",
        "rationale": spec["evidence_basis"],
        "reference_answer": parent["gold_answer"],
        "review_key": key,
        "human_review": "pending",
    }
    if key in spec.get("human_reviews", {}):
        review = spec["human_reviews"][key]
        if not isinstance(review["reviewer"], str) or not review["reviewer"].strip():
            raise ValueError(f"Missing human reviewer for {parent['id']}")
        date.fromisoformat(review["date"])
        if review["is_error"] is not is_error or review["error_types"] != error_types:
            raise ValueError(f"Disputed labels for {parent['id']}; resolve before freezing")
        verification.update(human_review="confirmed", human_confirmation=review)
    return verification


def make_pair(parent, spec):
    kind = spec["error_type"]
    if kind not in CATEGORIES or spec["template"].count("{slot}") != 1:
        raise ValueError(f"Invalid construction for {parent['id']}")
    if not spec["evidence_basis"] or spec["supported"] == spec["replacement"]:
        raise ValueError(f"Missing evidence rationale or ineffective edit for {parent['id']}")
    evidence = {item["id"]: item["text"] for item in parent["evidence"]}
    quotes = [exact_quote(evidence, excerpt) for excerpt in spec["excerpts"]]
    citations = list(dict.fromkeys(q["id"] for q in quotes))
    rows = []
    for is_error, slot in ((False, "supported"), (True, "replacement")):
        candidate = {
            "answer": spec["template"].format(slot=spec[slot]), "abstain": False,
            "citations": citations, "quotes": quotes, "calculation": None,
            "status": "ok", "calls": [],
        }
        if validate_citations(parent, candidate) is not True:
            raise ValueError(f"Untraceable citation for {parent['id']}")
        error_types = [kind] if is_error else []
        rows.append({
            "parent_id": parent["id"], "split": parent["split"], "question": parent["question"],
            "context": parent["context"], "evidence": parent["evidence"],
            "question_type": parent["question_type"], "candidate": candidate,
            "is_error": is_error, "error_types": error_types,
            "verification": verify_row(parent, spec, candidate, is_error, error_types),
        })
    return rows


def build_splits(data_dir=ROOT / "data"):
    metadata = json.loads((data_dir / "audit_pairs.json").read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    added = set()
    splits = {}
    for split, per_type in (("dev", 1), ("test", 10)):
        parents = load_jsonl(data_dir / "prepared" / f"financebench_{split}.jsonl")
        frozen_ids = set(manifest["splits"][f"financebench_{split}"]["ids"])
        if len(parents) != len(frozen_ids) or {p["id"] for p in parents} != frozen_ids:
            raise ValueError(f"Prepared {split} parent IDs differ from manifest")
        if split == "test" and frozen_ids - metadata["pairs"].keys() != set(metadata["excluded_test"]):
            raise ValueError("Test exclusions differ from manifest")
        rows = []
        for parent in parents:
            pid = parent["id"]
            if pid not in metadata["pairs"]:
                continue
            if pid in added or parent["split"] != split or parent["condition"] != "clean":
                raise ValueError(f"Unexpected or duplicate parent {pid}")
            added.add(pid)
            rows.extend(make_pair(parent, metadata["pairs"][pid]))
        counts = Counter(row["error_types"][0] for row in rows if row["is_error"])
        if counts != {kind: per_type for kind in CATEGORIES}:
            raise ValueError(f"Unbalanced {split} split: {counts}")
        # Attach opaque IDs after shuffling to keep labels out of the IDs and order.
        random.Random(manifest["seed"]).shuffle(rows)
        splits[split] = [dict(id=f"audit_{split}_{i:03}", **row) for i, row in enumerate(rows, 1)]
    if added != set(metadata["pairs"]):
        raise ValueError("Curated parent IDs missing from the frozen splits")
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify that both snapshots reproduce")
    args = parser.parse_args()
    for split, rows in build_splits().items():
        path = ROOT / "data" / "prepared" / f"audit_{split}.jsonl"
        payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
        if args.check:
            if not path.exists() or path.read_bytes() != payload.encode():
                raise SystemExit(f"{path} differs from the reproducible snapshot")
        else:
            path.write_bytes(payload.encode())
        print(f"{split}: {len(rows)} candidates, {len(rows)//2} parent questions")


if __name__ == "__main__":
    main()
