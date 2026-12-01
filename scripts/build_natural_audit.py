"""Rebuild D's frozen natural cohort from A's original FinanceBench answers."""
import json
import random
from pathlib import Path

from common.io_utils import ROOT, load_jsonl

# Recorded before the judges ran. Notes refer to the cited tables in A's archive.
# An error concerns the financial claim. A shortened quote alone is not a
# factual error if its data and attribution are supported by the cited table.
REVIEW = {
    "00283": ("numerical", "700m is estimated total separation cost. With about 90% incurred, roughly 70m remains. The reference 77.78m also differs from that calculation."),
    "01319": ("", "The income statement has no separate restructuring-cost line, and the question explicitly prescribes zero in that case."),
    "02608": ("", "Mean of 1228/39403, 897/39528 and 1233/40339 is 2.814%, or 2.8%."),
    "02981": ("arithmetic", "Mean of 2112/14082, 509/11303 and 1306/11503 is 10.3%, not 11.5%."),
    "03031": ("", "FY2021 current assets 19815 less current liabilities 13997 gives 5818 million."),
    "03069": ("", "D&A of 167 divided by revenue of 3991 is 4.184%, consistent with the candidate."),
    "03282": ("", "The FY2017 current-liability total is 5466312 thousand, equivalent to 5466.312 million."),
    "03471": ("", "Current assets of 5121.3 divided by current liabilities of 7491.5 gives 0.68."),
    "03849": ("arithmetic", "Three annual capex/revenue ratios using 270579/5162082, 739006/12899672 and 1486843/11763096 average 7.9%, not 9.0%."),
    "03856": ("", "Operating cash flow 2912853 divided by current liabilities 3527457 rounds to 0.83."),
    "03882": ("", "FY2020 net trade receivables are 1615.9 million in the balance sheet."),
    "04080": ("arithmetic", "24576 divided by average inventories of 6854 and 7367 rounds to 3.46, not 5.79."),
    "04103": ("numerical", "The specified DIO + DSO - DPO yields -3.70 days from sales 16865.2, COGS 11108.4 and the two years of working-capital balances."),
    "04171": ("unit", "Accounts payable 302578 is in thousands. The question asks for millions (302.578)."),
    "04209": ("", "Costco's FY2021 total assets line is 59268 million."),
    "04302": ("arithmetic", "The mean of 20441/36397, 19038/34350 and 17405/32376 is 55.1%, not 56.1%."),
    "04735": ("", "Operating cash flow of 1469502 divided by current liabilities of 2213556 rounds to 0.66."),
    "04784": ("numerical", "The first clause claims a decrease. The margins went from 4.08% to 4.27%, an increase. The candidate later contradicts itself."),
    "04980": ("", "4625 million of capital spending equals 4.625 billion; no rounding precision requested."),
    "05718": ("unit", "389 million of dividends is 0.389 billion. The bare answer 389 uses the wrong scale for the question."),
    "05915": ("arithmetic", "194579 divided by average net PP&E of 11349 and 10292 rounds to 17.98; the question requires two decimal places, and 17.94 differs."),
    "06247": ("arithmetic", "365 * ((46092+41433)/2) / (373396+43783-43046) = 42.69 days, not 41.71."),
    "06741": ("arithmetic", "For each of the three years add D&A to operating income before dividing by revenue. The average is 6.2%, not 4.2%."),
    "07507": ("", "Operating income increased from 903095 to 1493602, a 65.4% increase."),
    "07661": ("", "Operating cash flow of 381603 thousand is 381.603 million."),
    "09724": ("", "COGS 15357 divided by net revenues 38655 gives 39.73%."),
    "10130": ("", "365 * ((1174+1587)/2) / (7772+2438-2320) gives 63.86 days."),
    "10136": ("", "1 minus dividends 1244.5 divided by attributable net income 2707.3 rounds to 0.54."),
    "10420": ("", "The question says net income. The consolidated net loss line is 505; -505/35663 rounds to -0.01. The reference -0.02 instead fits parent-attributable loss of 546. Flag for independent review."),
    "10499": ("arithmetic", "16830 divided by mean inventories of 2721 and 2667 rounds to 6.25, not 1.25."),
}


def index(path: Path) -> dict:
    rows = load_jsonl(path)
    result = {row["id"]: row for row in rows}
    if not result or len(result) != len(rows):
        raise ValueError(f"Missing or duplicate records in {path}")
    return result


def build(root=ROOT):
    samples = index(root / "data/prepared/financebench_test.jsonl")
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    if set(samples) != set(manifest["splits"]["financebench_test"]["ids"]):
        raise ValueError("FinanceBench test parents differ from the frozen manifest")
    baseline = index(root / "results/A/A1_context.jsonl")
    labels = index(root / "results/A/error_labels.jsonl")
    archive_path = "results/A/for_b/A1_financebench_clean_and_stress.jsonl"
    archive = index(root / archive_path)
    flagged = sorted(i for i in samples if i in labels and labels[i]["error_types"])
    controls = random.Random(42).sample(sorted(set(samples) - set(flagged)), 30 - len(flagged))
    selected = sorted(flagged + controls)
    if {i.rsplit("_", 1)[1] for i in selected} != set(REVIEW):
        raise ValueError("A's archive changed. Review the selected cases before rebuilding.")
    rows = []
    for i in selected:
        s, a, raw = samples[i], baseline[i], archive[i]
        if (a["method"] != "A1_context" or a["status"] != "ok" or a["abstain"]
                or raw["answer"] != a["prediction"] or raw["abstain"] != a["abstain"]):
            raise ValueError(f"Incompatible archived answer: {i}")
        error, note = REVIEW[i.rsplit("_", 1)[1]]
        candidate = {k: raw[k] for k in ("answer", "abstain", "citations", "quotes")}
        rows.append({
            **{k: s[k] for k in ("parent_id", "split", "question", "context", "evidence", "question_type")},
            "id": "natural_" + i, "dataset": s["dataset"], "cohort": "natural",
            "candidate": {**candidate, "status": "ok", "calls": []},
            "is_error": bool(error), "error_types": [error] if error else [],
            "verification": {"basis": "A1 archive and independent evidence-based curator review",
                             "reviewer": "Codex", "human_review": "pending", "rationale": note,
                             "archive": archive_path, "cache_file": raw["cache_file"],
                             "a_auto_correct": a["correct"], "a_label_note": labels.get(i, {}).get("label_note")},
        })
    return rows


if __name__ == "__main__":
    path = ROOT / "data/prepared/audit_natural_test.jsonl"
    rows = build()
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{path.name}: {len(rows)} original answers, {sum(r['is_error'] for r in rows)} labeled errors")
