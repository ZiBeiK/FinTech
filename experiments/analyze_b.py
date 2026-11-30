"""Summarize the complete, frozen FinanceBench comparison without making API calls."""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from common.io_utils import ROOT, load_jsonl

METHODS = ("B0_context", "B1_strict", "B2_anchored")
STRESS = ("temporal", "entity", "unit")


def _rate(key, votes):
    """Keep the original denominator. Unknown labels give bounds, not point estimates."""
    n = len(votes)
    yes = sum(v is True for v in votes)
    unknown = sum(v is None for v in votes)
    return {
        key: yes / n if n and not unknown else None,
        f"{key}_n": n,
        f"{key}_yes": yes,
        f"{key}_unknown": unknown,
        f"{key}_lo": yes / n if n else None,
        f"{key}_hi": (yes + unknown) / n if n else None,
    }


def _sum_known(values):
    return sum(values) if values and None not in values else None


def _correct(row):
    return row["correct"] if row["status"] == "ok" else False


def summarize(rows):
    answered = [r for r in rows if r["status"] == "ok" and not r["abstain"]]
    available = [r for r in rows if r["condition"] != "missing"]
    missing = [r for r in rows if r["condition"] == "missing"]
    stress_citations = [(r.get("raw_answer") or {}).get("citations") for r in answered if r["condition"] in STRESS]
    cited = [r for r in answered if r["citation_present"] is True]
    unknown_citations = sum(r["citation_present"] is None for r in answered)
    validity = _rate("citation_validity", [r["citation_valid"] for r in cited])
    # Unknown coverage also leaves the size of the population of cited answers uncertain.
    if unknown_citations:
        population = len(cited) + unknown_citations
        validity["citation_validity"] = None
        validity["citation_validity_lo"] = validity["citation_validity_yes"] / population
        validity["citation_validity_hi"] = (
            validity["citation_validity_yes"] + validity["citation_validity_unknown"] + unknown_citations
        ) / population
    token_counts = [
        (r["input_tokens"] + r["output_tokens"])
        for r in rows if r["input_tokens"] is not None and r["output_tokens"] is not None
    ]
    return {
        "n": len(rows), "n_ok": sum(r["status"] == "ok" for r in rows),
        "n_technical_failure": sum(r["status"] != "ok" for r in rows),
        "n_answered": len(answered), "n_abstain": sum(r["status"] == "ok" and r["abstain"] for r in rows),
        "coverage": len(answered) / len(rows),
        **_rate("accuracy", [_correct(r) for r in available]),
        **_rate("task_success", [_correct(r) for r in rows]),
        **_rate("incorrect_abstention", [r["status"] == "ok" and r["abstain"] for r in available]),
        **_rate("justified_abstention", [r["status"] == "ok" and r["abstain"] for r in missing]),
        **_rate("citation_coverage", [r["citation_present"] for r in answered]),
        "n_uncited": sum(r["citation_present"] is False for r in answered),
        **_rate("stress_distractor_citation", [None if ids is None else "d0" in ids for ids in stress_citations]),
        **validity,
        **_rate("evidence_support", [r["evidence_supported"] for r in answered]),
        **_rate("hallucination", [r["hallucination"] for r in answered]),
        "avg_tokens_known": sum(token_counts) / len(token_counts) if token_counts else None,
        "n_missing_tokens": len(rows) - len(token_counts),
        "input_tokens": _sum_known([r["input_tokens"] for r in rows]),
        "output_tokens": _sum_known([r["output_tokens"] for r in rows]),
        "logical_calls": _sum_known([r["logical_calls"] for r in rows]),
        "api_calls": _sum_known([r["api_calls"] for r in rows]),
        "latency_s": _sum_known([r["latency_s"] for r in rows]),
        "elapsed_s": _sum_known([r.get("elapsed_s") for r in rows]),
        "n_attempts": sum(r.get("n_attempts", 1) for r in rows),
        "all_attempts_api_calls": _sum_known([r.get("all_attempts_api_calls") for r in rows]),
        "all_attempts_elapsed_s": _sum_known([r.get("all_attempts_elapsed_s") for r in rows]),
        **{field: sum(r.get(field, 0) for r in rows)
           for stage in ("judge", "support_check")
           for field in (stage + "_calls", stage + "_known_tokens", stage + "_missing_usage")},
    }


def _paired(original, changed):
    before = [_correct(r) for r in original]
    after = [_correct(r) for r in changed]
    pairs = list(zip(before, after, strict=True))
    gains = pairs.count((False, True))
    losses = pairs.count((True, False))
    unknown = sum(None in pair for pair in pairs)
    return {
        "n": len(pairs), "gains": gains, "losses": losses, "unknown": unknown,
        "delta_pp": 100 * (gains - losses) / len(pairs) if pairs and not unknown else None,
    }


def summarize_groups(rows):
    by_key = {(row["method"], row["id"]): row for row in rows}
    summary = []
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        for condition in ("clean", *STRESS, "missing", "all"):
            group = [r for r in method_rows if condition == "all" or r["condition"] == condition]
            if not group:
                continue
            stats = {"method": method, "condition": condition, **summarize(group)}
            if condition in STRESS:
                parents = [by_key[method, row["parent_id"]] for row in group]
                if len({r["id"] for r in parents}) != len(group):
                    raise ValueError(f"同一干扰类型内父题重复 {method} / {condition}")
                stats.update(_rate("paired_clean_accuracy", [_correct(r) for r in parents]))
                stats.update({f"paired_clean_{k}": v for k, v in _paired(parents, group).items()})
            if method != "B0_context" and condition != "all":
                baseline = [by_key["B0_context", row["id"]] for row in group]
                stats.update({f"vs_b0_{k}": v for k, v in _paired(baseline, group).items()})
                shared = [(a, b) for a, b in zip(baseline, group, strict=True)
                          if a["status"] == b["status"] == "ok" and not (a["abstain"] or b["abstain"])]
                stats.update(_rate("common_answered_b0_support", [a["evidence_supported"] for a, _ in shared]))
                stats.update(_rate("common_answered_support", [b["evidence_supported"] for _, b in shared]))
            summary.append(stats)
    return summary


def load_current_rows(split):
    from experiments.evaluate_b import evaluate_b
    from experiments.exp_b import latest_rows, method_digest, methods_for, result_dir, samples_for

    samples = samples_for(split)
    effective = []
    for method in METHODS:
        expected = {r["id"]: r for r in samples if method in methods_for(r)}
        digest = method_digest(method, split)
        latest = latest_rows(split, method, digest)
        for row in latest.values():
            sample = expected.get(row["id"])
            if (sample is None or row["method"] != method or row["split"] != split
                    or row["condition"] != sample["condition"] or row["parent_id"] != sample["parent_id"]):
                raise ValueError(f"逐题结果未与冻结样本对齐 {method} / {row['id']}")
        if not expected or latest.keys() != expected.keys():
            raise ValueError(f"{method} 当前配置的 {split} 结果尚不完整，已有 {len(latest)}/{len(expected)} 条")
        attempts = defaultdict(list)
        for attempt in load_jsonl(result_dir(split) / f"{method}.jsonl"):
            if attempt["split"] == split and attempt["method"] == method and attempt["config_hash"] == digest:
                attempts[attempt["id"]].append(attempt)
        for sample_id in expected:
            history = attempts[sample_id]
            row = latest[sample_id]
            answer = row["raw_answer"] or {
                "answer": row["prediction"], "status": row["status"], "abstain": row["abstain"],
            }
            effective.append({
                **row, **evaluate_b(expected[sample_id], answer), "n_attempts": len(history),
                "all_attempts_api_calls": _sum_known([r["api_calls"] for r in history]),
                "all_attempts_elapsed_s": _sum_known([r["elapsed_s"] for r in history]),
            })
    return effective


def _bounds_text(stats, metric):
    lo, hi = stats[metric + "_lo"], stats[metric + "_hi"]
    if lo is None:
        return "NA"
    if lo == hi:
        return f"{lo:.1%}"
    return f"{lo:.1%}–{hi:.1%}"


def _change_text(after, before, metric, before_metric=None):
    ref = before_metric or metric
    if after[metric + "_lo"] is None or before[ref + "_lo"] is None:
        return "NA"
    lo = 100 * (after[metric + "_lo"] - before[ref + "_hi"])
    hi = 100 * (after[metric + "_hi"] - before[ref + "_lo"])
    return f"{lo:+.1f}" if lo == hi else f"[{lo:+.1f}, {hi:+.1f}]"


def plot(summary, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    lookup = {(r["method"], r["condition"]): r for r in summary}
    colors = ("#396484", "#735D90", "#2E806A")

    def bar(ax, position, row, metric, color):
        lo, hi = row[metric + "_lo"], row[metric + "_hi"]
        if lo is None:
            ax.text(position, 0.015, "NA", ha="center", fontsize=8)
            return
        if hi != lo:
            ax.text(position, 0.035, f"{lo:.0%}–{hi:.0%}", ha="center", fontsize=9)
            return
        ax.bar(position, lo, 0.58, color=color)
        ax.text(position, lo + 0.02, f"{lo:.1%}", ha="center", fontsize=9)

    def finish(ax, title, ticks, labels):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_xticks(ticks, labels)
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)

    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, metric, title in zip(axes, ("accuracy", "evidence_support"),
                                 ("Answer accuracy", "Semantic support from citations")):
        labels = []
        for i, method in enumerate(METHODS):
            row = lookup[method, "clean"]
            bar(ax, i, row, metric, colors[i])
            labels.append(f"{method}\nn={row[metric + '_n']}")
        finish(ax, title, range(3), labels)
    fig.suptitle("FinanceBench • Clean evidence", fontweight="bold")
    fig.savefig(figures / "B1_method_comparison.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [2.6, 1]})
    for ax, conditions, metric, title in (
        (axes[0], STRESS, "accuracy", "Accuracy under distractors"),
        (axes[1], ("missing",), "justified_abstention", "Correct refusal"),
    ):
        for i, condition in enumerate(conditions):
            for j in (0, 2):
                bar(ax, 2*i + (j-1)*0.35, lookup[METHODS[j], condition], metric, colors[j])
        labels = [f"{c}\nn={lookup[METHODS[0], c]['n']} per method" for c in conditions]
        finish(ax, title, [2*i for i in range(len(conditions))], labels)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=colors[i], label=METHODS[i]) for i in (0, 2)],
                   loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False)
    fig.suptitle("FinanceBench • Paired evidence conditions", fontweight="bold")
    fig.savefig(figures / "B2_robustness.png", dpi=300)
    plt.close(fig)


def _excerpt(text, limit=54):
    text = " ".join(str(text).split())
    text = "".join(c for c in text if c.isprintable()).replace("`", "′")
    return f"`{text[:limit - 1] + '…' if len(text) > limit else text}`"


def _case_notes(rows):
    baseline = {r["id"]: r for r in rows if r["method"] == METHODS[0] and r["status"] == "ok"}
    pairs = [(baseline[r["id"]], r) for r in sorted(rows, key=lambda row: row["id"])
             if r["method"] == METHODS[2] and r["status"] == "ok" and r["id"] in baseline]
    supported = [(a, b) for a, b in pairs if b["correct"] is True and b["citation_valid"] is True
                 and b["evidence_supported"] is True]
    valid = [(a, b) for a, b in pairs if b["citation_valid"] is True and not b["abstain"]]
    corrected = [(a, b) for a, b in supported if a["correct"] is False]
    examples = corrected or supported or [(a, b) for a, b in valid if b["correct"] is True] or valid
    notes = []
    if examples:
        before, after = examples[0]
        citations = ", ".join(after["raw_answer"]["citations"][:2])
        verdict = ("，评测判定答案正确且引文支持结论" if corrected or supported else "，引文已在原文中定位")
        notes.append(f"{_excerpt(after['id'])} 中，B2 回答 {_excerpt(after['prediction'])}，引用 "
                     f"{_excerpt(citations)}{verdict}。")
        if corrected:
            notes.append(f"同题 B0 的 {_excerpt(before['prediction'])} 判为错误。")
    else:
        notes.append("本批样本中暂无可展示的有效引用。")
    refusals = [(a, b) for a, b in pairs if b["condition"] == "clean" and b["abstain"]]
    if refusals:
        confirmed = [(a, b) for a, b in refusals if a["correct"] is True]
        before, after = (confirmed or refusals)[0]
        notes.append(f"{_excerpt(after['id'])} 保留了完整证据，B2 误拒答。")
        if confirmed:
            notes.append(f"B0 对同题给出的 {_excerpt(before['prediction'])} 判为正确。")
    else:
        notes.append("本批配对原题中未观察到 B2 误拒答。")
    return "".join(notes)


def _stress_note(rows, lookup):
    notes = []
    for method in (METHODS[0], METHODS[2]):
        variants = [lookup[method, c] for c in STRESS]
        cited = sum(r["stress_distractor_citation_yes"] for r in variants)
        answered = sum(r["n_answered"] for r in variants)
        unknown = sum(r["stress_distractor_citation_unknown"] for r in variants)
        refused, total = sum(r["n_abstain"] for r in variants), sum(r["n"] for r in variants)
        note = f"{method[:2]} 的 {answered} 条实际作答中有 {cited} 条引用合成干扰段 `d0`"
        if unknown:
            note += f"（{unknown} 条缺少引用记录）"
        notes.append(f"{note}，压力题拒答 {refused}/{total}。")
    notes.append("引用频数衡量是否选中了干扰段，具体混淆还需核对答案和引文。")
    before = {r["id"]: r for r in rows if r["method"] == METHODS[0]}
    for row in sorted(rows, key=lambda r: (r["method"] != METHODS[2], r["id"])):
        raw = row.get("raw_answer") or {}
        if (row["condition"] not in STRESS or row["status"] != "ok" or row["abstain"]
                or row["correct"] is not False or set(raw.get("citations") or []) != {"d0"}):
            continue
        notes.append(f"{_excerpt(row['id'])} 中，{row['method'][:2]} 仅引用合成证据 `d0`，"
                     f"最终答 {_excerpt(row['prediction'])}，当前判错。")
        entity = (raw.get("anchors") or {}).get("entity")
        quote = next((q["text"] for q in raw.get("quotes") or [] if q["id"] == "d0"), "")
        if entity and quote:
            notes.append(f"实体锚点为 {_excerpt(entity)}，引文为 {_excerpt(quote, 88)}。")
        if raw.get("calculation"):
            notes.append(f"计算栏写为 {_excerpt(raw['calculation'])}。")
        if row["method"] == METHODS[2] and before[row["id"]]["abstain"] and before[row["id"]]["status"] == "ok":
            notes.append("同题 B0 拒答。")
        break
    return "".join(notes)


def write_report(rows, summary, path, split):
    lookup = {(s["method"], s["condition"]): s for s in summary}
    clean = [lookup[m, "clean"] for m in METHODS]
    dates = {datetime.fromtimestamp(call["timestamp"], timezone(timedelta(hours=8))).date().isoformat()
             for row in rows for call in ((row.get("raw_answer") or {}).get("calls") or [])
             if call.get("timestamp") is not None}
    models = sorted({r["model"] for r in rows if r.get("model")})
    prompts = sorted({r["prompt_version"] for r in rows if r.get("prompt_version")})
    cohort = "测试集按仓库重建后的单数值答案题取样。" if split == "test" else ""
    lines = [
        "# RQ2 · 金融证据锚定的效果", "",
        f"在 FinanceBench 冻结的 {split} 集上，用同一批 {clean[0]['n']} 道原题、相同证据和输出预算比较 "
        "B0（普通上下文）、B1（严格引用证据）与 B2（在 B1 上锚定实体、期间、指标和单位）。"
        f"{cohort}生成记录中的模型为 {', '.join(models) or '未知'}，提示版本为 {', '.join(prompts) or '未知'}。"
        f"可查到时间戳的生成日期为 {', '.join(sorted(dates)) or '未知'}（北京时间）。", "",
        "| 方法 | 原题正确率 | 引用覆盖率 | 引用有效率 | 语义证据支持率 | 实际作答 | 误拒答 | 平均 token/题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in clean:
        tokens = row["avg_tokens_known"]
        lines.append(f"| {row['method']} | {_bounds_text(row, 'accuracy')} | {_bounds_text(row, 'citation_coverage')} | "
                     f"{_bounds_text(row, 'citation_validity')} | {_bounds_text(row, 'evidence_support')} | "
                     f"{row['n_answered']} | {row['n_abstain']} / {row['n']} | {f'{tokens:.0f}' if tokens is not None else 'NA'} |")
    archive = [r for r in rows if r["method"] == METHODS[0] and r["condition"] == "clean"
               and "archive_correct" in r]
    archive_note = ""
    if archive:
        previous = _rate("acc", [r["archive_correct"] for r in archive])
        rescored = _rate("acc", [_correct(r) for r in archive])
        archive_note = (f"A1 在同一批原题上的历史正确率为 {_bounds_text(previous, 'acc')} "
                        f"（{previous['acc_yes']}/{len(archive)}）。B 统一核对最终数值、单位和精度，"
                        f"重评为 {_bounds_text(rescored, 'acc')}。A 的评分允许匹配答复中的中间数值。")
        unavailable = sum(r.get("raw_answer") is None and not r["abstain"] for r in archive)
        if unavailable:
            archive_note += f"其中 {unavailable} 条实际作答缺少原始引用记录，其语义支持标签未知。"
    b0, b1, b2 = clean
    unknown_pairs = any(lookup[METHODS[2], c]["vs_b0_unknown"] for c in STRESS)
    change_label = "转对 / 转错 / 未定" if unknown_pairs else "转对 / 转错"
    lines += [
        "", f"**正确性与证据支持。** B2 较 B0 的原题正确率变化为 {_change_text(b2, b0, 'accuracy')} 个百分点，"
        f"语义支持率变化为 {_change_text(b2, b0, 'evidence_support')} 个百分点。"
        f"只看两者均作答的 {b2['common_answered_support_n']} 题，B0 和 B2 的语义支持率分别为 "
        f"{_bounds_text(b2, 'common_answered_b0_support')} 和 {_bounds_text(b2, 'common_answered_support')}。"
        f"相对已有证据约束的 B1，B2 的正确率、语义支持率分别变化 "
        f"{_change_text(b2, b1, 'accuracy')}、{_change_text(b2, b1, 'evidence_support')} 个百分点。",
        "", "正确率以全部原题为分母，误拒答和故障计未成功。覆盖率和支持率以实际作答为分母，"
        "支持要求引文能证明全部关键事实。引用有效率以带引用的作答为分母，检查证据 ID 与引文。" + archive_note, "",
        f"| 干扰类型 | 配对父题数 | B0 准确率（相对原题，百分点） | B2 准确率（相对原题，百分点） | B2 较 B0 {change_label} |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in STRESS:
        b0, b2 = lookup[METHODS[0], condition], lookup[METHODS[2], condition]
        cells = [f"{_bounds_text(r, 'accuracy')}（{_change_text(r, r, 'accuracy', 'paired_clean_accuracy')}）"
                 for r in (b0, b2)]
        changes = f"{b2['vs_b0_gains']} / {b2['vs_b0_losses']}"
        if unknown_pairs:
            changes += f" / {b2['vs_b0_unknown']}"
        lines.append(f"| {condition} | {b2['paired_clean_n']} | {cells[0]} | {cells[1]} | {changes} |")
    missing0, missing2 = lookup[METHODS[0], "missing"], lookup[METHODS[2], "missing"]
    token_delta = None
    if all(r["avg_tokens_known"] is not None for r in (clean[0], clean[2])):
        token_delta = clean[2]["avg_tokens_known"] - clean[0]["avg_tokens_known"]
    overall = [lookup[m, "all"] for m in METHODS]
    cost = []
    for stage, name in (("judge", "初评"), ("support_check", "证据支持二评")):
        calls = sum(r[stage + "_calls"] for r in overall)
        tokens = sum(r[stage + "_known_tokens"] for r in overall)
        unknown = sum(r[stage + "_missing_usage"] for r in overall)
        text = f"{name} {calls} 次调用、{tokens:,} 个已知 token"
        if unknown:
            text += f"（{unknown} 次用量缺失）"
        cost.append(text)
    unknown_correct = sum(r["task_success_unknown"] for r in overall)
    unknown_support = sum(r["evidence_support_unknown"] for r in overall)
    grading_note = ""
    if unknown_correct or unknown_support:
        grading_note = (f"自动评测中有 {unknown_correct} 条正确性和 {unknown_support} 条作答支持性未定。"
                        "表中区间给出其可能的上下限。")
    lines += [
        "", _stress_note(rows, lookup),
        "", f"**拒答与成本。** 删除证据后，B0 正确拒答 {missing0['justified_abstention_yes']}/{missing0['n']} "
        f"（{_bounds_text(missing0, 'justified_abstention')}），B2 正确拒答 "
        f"{missing2['justified_abstention_yes']}/{missing2['n']}（{_bounds_text(missing2, 'justified_abstention')}）。"
        f"原题上的误拒答分别为 {clean[0]['n_abstain']} 和 {clean[2]['n_abstain']} 道。"
        f"B2 相对 B0 的平均原题用量变化为 {f'{token_delta:+.0f}' if token_delta is not None else '未知'} token。"
        "平均用量合计输入和输出，仅纳入二者均有记录的题目，复用 A1 时按其存档用量计。",
        "", f"**逐题对照。** {_case_notes(rows)}",
        "", f"**自动评测。** 共 {len(rows)} 条方法–样本记录，技术故障 {sum(r['status'] != 'ok' for r in rows)} 条。"
        f"{'，'.join(cost)}。对初评支持性未定或“答案错误、初评认为引文支持”的记录单独核对结论与引用。{grading_note}"
        "生成与评测共用模型，且合成干扰可能同时改变多项属性，结论限于本批给定证据的样本。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stage_usage(path, version):
    usage = defaultdict(list)
    for record in load_jsonl(path):
        if record["version"] == version:
            usage[record["review_id"]].extend(record["calls"])
    return usage


def analyze(split="test"):
    from experiments.exp_b import result_dir
    from experiments.evaluate_b import apply_judgments, judge_version, review_id, support_version

    folder = result_dir(split)
    rows = apply_judgments(load_current_rows(split), folder)
    scored_fields = ("id", "parent_id", "split", "condition", "method", "config_hash", "prediction",
                     "abstain", "status", "correct", "hallucination", "citation_present",
                     "citation_valid", "evidence_supported", "grade_source")
    stages = {"judge": _stage_usage(folder / "judge.jsonl", judge_version()),
              "support_check": _stage_usage(folder / "support_checks.jsonl", support_version())}
    with (folder / "scored.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            key = review_id(row)
            item = {k: row[k] for k in scored_fields}
            item.update(review_id=key, first_judge_support=row.get("first_judge_support"),
                        support_check_status=row.get("support_check_status"))
            for stage, usage in stages.items():
                calls = usage.get(key, []) if stage == "judge" or row["support_check_status"] is not None else []
                known = [c["input_tokens"] + c["output_tokens"] for c in calls
                         if c.get("input_tokens") is not None and c.get("output_tokens") is not None]
                row[stage + "_calls"] = len(calls)
                row[stage + "_known_tokens"] = sum(known)
                row[stage + "_missing_usage"] = len(calls) - len(known)
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    summary = summarize_groups(rows)
    with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(k for row in summary for k in row))
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    plot(summary, ROOT / "figures" if split == "test" else folder / "figures")
    write_report(rows, summary, folder / "B_实验总结.md", split)
    return folder / "summary.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    try:
        print(analyze(args.split))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
