"""Probe B2/C2/D2 on two dev questions. JSONL shows verdicts; exit status tracks technical failures."""

import json

from common.io_utils import ROOT, load_jsonl, public_sample
from modules.audit import detect_hallucination
from modules.calculator import numerical_verify
from modules.grounding import grounded_generate


def probe(sample, *, numerical):
    initial = grounded_generate(sample)
    audit = detect_hallucination(sample, initial)
    stages = [("B2", "public_sample", initial), ("D2_initial", "B2", audit)]
    if numerical and initial["status"] == audit["status"] == "ok":
        # Probe both repair interfaces independently from the same initial answer.
        regenerated = grounded_generate(sample, feedback=audit)
        revised = numerical_verify(sample, initial)
        stages.extend([
            ("B2_feedback", "D2_initial", regenerated),
            ("D2_after_B2", "B2_feedback", detect_hallucination(sample, regenerated)),
            ("C2", "B2", revised), ("D2_after_C2", "C2", detect_hallucination(sample, revised)),
        ])
    fields = ("answer", "abstain", "checks", "insufficient_evidence", "error_types", "risk", "is_error", "reason")
    call_fields = ("request_id", "call_key", "timestamp", "model", "cache_hit", "input_tokens", "output_tokens", "error")
    trace = []
    for module, source, result in stages:
        trace.append({
            "stage": module, "input_from": source, "status": result["status"],
            **{k: result[k] for k in fields if k in result},
            "calls": [{k: c[k] for k in call_fields if k in c} for c in result["calls"]],
        })
    return {"id": sample["id"], "split": "dev", "stages": trace}


def main():
    examples = (("finqa_dev", "AES/2017/page_175.pdf-1", True),
                ("missing_dev", "financebench_id_00222__missing", False))
    success = True
    for dataset, case_id, numerical in examples:
        samples = load_jsonl(ROOT / "data/prepared" / f"{dataset}.jsonl")
        sample = next(row for row in samples if row["id"] == case_id)
        record = probe(public_sample(sample), numerical=numerical)
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        if any(step["status"] != "ok" for step in record["stages"]):
            success = False
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
