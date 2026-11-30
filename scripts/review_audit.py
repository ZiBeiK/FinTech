"""Prepare D's review sheet and validate reviewer provenance and frozen inputs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from common.io_utils import ROOT
from experiments.exp_d import cohort_rows, data_path, input_digest
from modules.audit import ERROR_TYPES

SUITES = ("synthetic_dev", "synthetic_test", "natural_test")
FROZEN = ("suite", "id", "parent_id", "question", "document", "candidate",
          "proposed_is_error", "proposed_error_types", "label_basis", "input_hash")
EDITABLE = ("reviewer", "verdict", "corrected_is_error", "corrected_error_types", "review_note")
COLUMNS = FROZEN + EDITABLE + ("reviewer_kind",)
DEFAULT_SHEET = ROOT / "results/D/review_queue.csv"


def review_items(root=ROOT):
    items = {}
    for suite in SUITES:
        cohort, split = suite.split("_")
        rows = cohort_rows(data_path(root, split, cohort), split)
        for row in rows:
            case = row["id"]
            if case in items:
                raise ValueError(f"重复候选 ID：{case}")
            candidate = {k: v for k, v in row["candidate"].items() if k not in ("calls", "status")}
            verification = row["verification"]
            basis = verification.get("rationale") or verification.get("basis", "")
            items[case] = {
                "suite": suite, "id": case, "parent_id": row["parent_id"],
                "question": row["question"], "document": row["context"],
                "candidate": json.dumps(candidate, ensure_ascii=False),
                "proposed_is_error": str(row["is_error"]).lower(),
                "proposed_error_types": ",".join(row["error_types"]), "label_basis": basis,
                "input_hash": input_digest(row),
            }
    return items


def make_sheet(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves a reviewer's in-progress work on reruns.
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(items.values())


def _checked_label(row):
    case = row["id"]
    reviewer, verdict, flag, types, note = (row[key].strip() for key in EDITABLE)
    if not verdict:
        if flag or types:
            raise ValueError(f"{case} 填写了改标，但缺少 verdict=correct")
        return None
    if not reviewer or verdict not in ("accept", "correct"):
        raise ValueError(f"{case} 需要 reviewer 和 verdict=accept 或 correct")
    # Previous versions of this sheet were exclusively for human sign-off.
    kind = row.get("reviewer_kind", "human").strip()
    if kind not in ("human", "codex") or (kind == "codex" and not note):
        raise ValueError(f"{case} 需要 reviewer_kind=human 或 codex；受托复核还须逐条填写依据")
    if verdict == "accept":
        if flag or types:
            raise ValueError(f"{case} accept 行应保留空白的改标字段")
        flag, types = row["proposed_is_error"], row["proposed_error_types"]
    elif flag.lower() not in ("true", "false") or not note:
        raise ValueError(f"{case} 改标需要 corrected_is_error=true/false 以及 review_note")
    flag = flag.lower() == "true"
    labels = [s.strip() for s in types.split(",")] if types else []
    if (len(set(labels)) != len(labels) or any(s not in ERROR_TYPES for s in labels)
            or flag != bool(labels)):
        raise ValueError(f"{case} 错误答案须填写逗号分隔的合法错误类型，正确答案须留空")
    cohort, split = row["suite"].split("_")
    return {"id": case, "cohort": cohort, "split": split, "input_hash": row["input_hash"],
            "source_is_error": row["proposed_is_error"] == "true",
            "source_error_types": row["proposed_error_types"].split(",") if row["proposed_error_types"] else [],
            "is_error": flag, "error_types": labels, "reviewer": reviewer,
            "reviewer_kind": kind, "verdict": verdict, "review_note": note}


def check_sheet(path, items, suites=SUITES):
    counts = {suite: Counter() for suite in suites}
    required = {case for case, item in items.items() if item["suite"] in counts}
    labels, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or sorted(reader.fieldnames) not in (sorted(COLUMNS), sorted(FROZEN + EDITABLE)):
            raise ValueError("审核表的列名与模板不一致")
        for row in reader:
            case = row["id"]
            if case not in items or case in seen or None in row or None in row.values():
                raise ValueError(f"候选 ID、重复行或列数异常：{case}")
            seen.add(case)
            # Excel may serialize a logical TRUE/FALSE cell in uppercase.
            row["proposed_is_error"] = row["proposed_is_error"].lower()
            for field in FROZEN:
                if row[field].replace("\r\n", "\n") != items[case][field].replace("\r\n", "\n"):
                    raise ValueError(f"{case} 的只读列 {field} 与冻结数据不一致")
            if case not in required:
                continue
            label = _checked_label(row)
            counts[row["suite"]][label["verdict"] if label else "pending"] += 1
            if label:
                labels.append(label)
    if required - seen:
        raise ValueError(f"审核表缺少 {len(required - seen)} 个选定范围内的候选答案")
    return counts, labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("make", "check"),
                        help="make 创建空白审核表；check 核验已填写的表")
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--split", choices=("dev", "test"), help="选择开发集或测试集")
    scope.add_argument("--suite", choices=SUITES, help="选择一个样本组")
    parser.add_argument("--labels-out", type=Path,
                        help="选定范围全部复核后，向新 JSONL 文件导出标签和复核来源")
    args = parser.parse_args(argv)
    if args.action == "make" and args.labels_out:
        parser.error("--labels-out 仅用于 check")
    try:
        items = review_items()
        suites = SUITES
        if args.suite:
            suites = (args.suite,)
        elif args.split:
            suites = [suite for suite in SUITES if suite.endswith("_" + args.split)]
        if args.action == "make":
            selected = {case: item for case, item in items.items() if item["suite"] in suites}
            make_sheet(args.sheet, selected)
            print(f"{len(selected)} 条，已创建 {args.sheet}")
            print("填写 reviewer、reviewer_kind 与 verdict。认可填 accept；改标填 correct、corrected_is_error、"
                  "corrected_error_types 和 review_note。类型用英文逗号分隔。")
            return 0
        counts, labels = check_sheet(args.sheet, items, suites)
        for suite, group in counts.items():
            print(f"{suite}: accept={group['accept']}, correct={group['correct']}, pending={group['pending']}")
        for label in labels:
            if label["verdict"] == "correct":
                print(json.dumps(label, ensure_ascii=False))
        if any(group["pending"] for group in counts.values()):
            return 1
        if args.labels_out:
            with args.labels_out.open("x", encoding="utf-8", newline="\n") as handle:
                for label in labels:
                    handle.write(json.dumps(label, ensure_ascii=False) + "\n")
            print(f"已导出 {len(labels)} 条复核标签：{args.labels_out}")
        return 0
    except FileExistsError as exc:
        parser.exit(2, f"文件已存在，保留原件：{exc.filename}\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"审核表错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
