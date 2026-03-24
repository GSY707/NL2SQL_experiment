"""
测试报告合并脚本

将多次运行 run_batch_test.py 生成的 .json（和可选的 .md）报告合并为单份报告。
对于重复的数据点（同一数据集 / 模型 / 策略），按各次测试的样本数进行加权平均。

用法：
    # 合并多个 JSON 报告，生成合并后的 .json 和 .md
    python -m src.scripts.merge_reports \\
        --input log/reports/run1.json log/reports/run2.json \\
        --output log/reports/merged_report.json

    # 只生成 JSON（不生成 Markdown）
    python -m src.scripts.merge_reports \\
        --input run1.json run2.json \\
        --output merged.json --no-markdown
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# ============================================================
# 合并逻辑（与 visualize_elo.merge_results 一致）
# ============================================================

def merge_results(results: list[dict]) -> list[dict]:
    """合并多次测试结果，对重复的 (dataset, model, strategy) 组合按样本数加权平均。

    Args:
        results: 来自一个或多个 JSON 报告文件的实验结果列表。

    Returns:
        合并后的结果列表，每个 (dataset, model, strategy) 组合最多一条记录。
    """
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        key = (r.get("dataset", ""), r.get("model", ""), r.get("strategy", ""))
        groups.setdefault(key, []).append(r)

    merged: list[dict] = []
    for key, group in groups.items():
        if len(group) == 1:
            merged.append(group[0])
            continue

        dataset, model, strategy = key

        valid = [r for r in group if r.get("status") != "error" and r.get("execution_accuracy") is not None]
        if not valid:
            merged.append(group[0])
            continue

        weights = [r.get("total", 1) or 1 for r in valid]
        total_weight = sum(weights)

        exec_acc = sum(r["execution_accuracy"] * w for r, w in zip(valid, weights)) / total_weight

        em_pairs = [(r["exact_match_accuracy"], r.get("total", 1) or 1)
                    for r in valid if r.get("exact_match_accuracy") is not None]
        if em_pairs:
            em_total = sum(w for _, w in em_pairs)
            exact_match_acc: Optional[float] = sum(a * w for a, w in em_pairs) / em_total
        else:
            exact_match_acc = None

        diff_totals: dict[str, int] = {}
        for r in valid:
            for diff, metrics in r.get("by_difficulty", {}).items():
                diff_totals[diff] = diff_totals.get(diff, 0) + (metrics.get("count", 0) or 0)

        by_difficulty: dict[str, dict] = {}
        for diff, total_count in diff_totals.items():
            acc_sum = 0.0
            evaluated_sum = 0
            for r in valid:
                m = r.get("by_difficulty", {}).get(diff)
                if m is None:
                    continue
                cnt = m.get("count", 0) or 0
                if total_count > 0:
                    acc_sum += m.get("execution_accuracy", 0) * cnt / total_count
                evaluated_sum += m.get("evaluated", cnt)
            by_difficulty[diff] = {
                "count": total_count,
                "evaluated": evaluated_sum,
                "execution_accuracy": round(acc_sum, 4),
            }

        status_values = {r.get("status") for r in valid}
        merged_status = "completed" if status_values == {"completed"} else "partial"

        merged.append({
            "dataset": dataset,
            "model": model,
            "strategy": strategy,
            "status": merged_status,
            "total": sum(r.get("total", 0) or 0 for r in valid),
            "completed": sum(r.get("completed", 0) or 0 for r in valid),
            "failed": sum(r.get("failed", 0) or 0 for r in valid),
            "skipped": sum(r.get("skipped", 0) or 0 for r in valid),
            "elapsed_seconds": round(sum(r.get("elapsed_seconds", 0) or 0 for r in valid), 1),
            "total_input_tokens": sum(r.get("total_input_tokens", 0) or 0 for r in valid),
            "total_output_tokens": sum(r.get("total_output_tokens", 0) or 0 for r in valid),
            "execution_accuracy": round(exec_acc, 4),
            "exact_match_accuracy": round(exact_match_acc, 4) if exact_match_acc is not None else None,
            "by_difficulty": by_difficulty,
        })

    return merged


# ============================================================
# Markdown 报告生成
# ============================================================

def generate_markdown(results: list[dict], source_files: list[str]) -> str:
    """将合并后的结果列表渲染为 Markdown 报告。"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    datasets = sorted({r.get("dataset", "") for r in results if r.get("dataset")})
    strategies = sorted({r.get("strategy", "") for r in results if r.get("strategy")})

    status_label = {
        "completed": "✅ completed",
        "partial": "⚠️ partial",
        "failed": "❌ failed",
        "skipped": "⏭️ skipped(resume)",
    }

    lines = [
        "# NL2SQL 合并测试报告",
        "",
        f"**生成时间**: {timestamp}",
        f"**合并来源**: {', '.join(os.path.basename(f) for f in source_files)}",
        f"**策略**: {', '.join(strategies)}",
        f"**数据集**: {', '.join(datasets)}",
        "",
        "## 总览",
        "",
        "| 数据集 | 策略 | 模型 | 样本数 | 完成数 | 失败数 | 跳过数 | 执行准确率 | 精确匹配率 | Input Tokens | Output Tokens | 用时(s) | 状态 |",
        "|--------|------|------|--------|--------|--------|--------|-----------|-----------|-------------|--------------|---------|------|",
    ]

    for r in sorted(results, key=lambda x: (x.get("dataset", ""), x.get("strategy", ""), x.get("model", ""))):
        if r.get("status") != "error":
            exec_acc = f"{r['execution_accuracy']:.2%}" if r.get("execution_accuracy") is not None else "N/A"
            em_acc = f"{r['exact_match_accuracy']:.2%}" if r.get("exact_match_accuracy") is not None else "—"
            in_tok = f"{r.get('total_input_tokens', 0):,}"
            out_tok = f"{r.get('total_output_tokens', 0):,}"
            state_text = status_label.get(r.get("status", ""), r.get("status", ""))
            lines.append(
                f"| {r.get('dataset', '')} | {r.get('strategy', '')} | {r.get('model', '')} "
                f"| {r.get('total', '?')} | {r.get('completed', '?')} | {r.get('failed', '?')} | {r.get('skipped', 0)} "
                f"| {exec_acc} | {em_acc} | {in_tok} | {out_tok} "
                f"| {r.get('elapsed_seconds', '?')} | {state_text} |"
            )
        else:
            lines.append(
                f"| {r.get('dataset', '')} | {r.get('strategy', '')} | {r.get('model', '')} "
                f"| — | — | — | — | — | — | — | — "
                f"| {r.get('elapsed_seconds', '?')} | ❌ {str(r.get('error', 'unknown'))[:30]} |"
            )

    # Per-dataset breakdown
    lines.extend(["", "## 按数据集汇总", ""])
    for dataset in datasets:
        dataset_results = [r for r in results if r.get("dataset") == dataset and r.get("status") != "error"]
        if not dataset_results:
            continue
        lines.append(f"### {dataset.upper()}")
        lines.append("")
        lines.append("| 策略 | 模型 | 执行准确率 | 样本数 | Input Tokens | Output Tokens | 用时(s) |")
        lines.append("|------|------|-----------|--------|-------------|--------------|---------|")
        for r in dataset_results:
            exec_acc = f"{r['execution_accuracy']:.2%}" if r.get("execution_accuracy") is not None else "N/A"
            in_tok = f"{r.get('total_input_tokens', 0):,}"
            out_tok = f"{r.get('total_output_tokens', 0):,}"
            lines.append(
                f"| {r.get('strategy', '')} | {r.get('model', '')} | {exec_acc} "
                f"| {r.get('total', '?')} | {in_tok} | {out_tok} | {r.get('elapsed_seconds', '?')} |"
            )
        for r in dataset_results:
            if r.get("by_difficulty"):
                lines.append("")
                lines.append(f"**{r.get('strategy', '')} / {r.get('model', '')}** 按难度:")
                lines.append("")
                lines.append("| 难度 | 数量 | 准确率 |")
                lines.append("|------|------|--------|")
                for diff, metrics in sorted(r["by_difficulty"].items()):
                    lines.append(
                        f"| {diff} | {metrics.get('count', '?')} | {metrics.get('execution_accuracy', 0):.2%} |"
                    )
        lines.append("")

    # Token summary
    lines.extend(["## Token 开销汇总", ""])
    lines.append("| 数据集 | 策略 | 模型 | Input Tokens | Output Tokens | Total Tokens |")
    lines.append("|--------|------|------|-------------|--------------|-------------|")
    for r in sorted(results, key=lambda x: (x.get("dataset", ""), x.get("strategy", ""), x.get("model", ""))):
        if r.get("status") != "error":
            in_tok = r.get("total_input_tokens", 0)
            out_tok = r.get("total_output_tokens", 0)
            total = in_tok + out_tok
            lines.append(
                f"| {r.get('dataset', '')} | {r.get('strategy', '')} | {r.get('model', '')} "
                f"| {in_tok:,} | {out_tok:,} | {total:,} |"
            )
    lines.append("")

    return "\n".join(lines)


# ============================================================
# CLI 入口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="合并多次 run_batch_test.py 生成的 JSON / Markdown 报告",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i",
        metavar="JSON_FILE",
        nargs="+",
        required=True,
        help="要合并的 JSON 报告文件（可指定多个）",
    )
    parser.add_argument(
        "--output", "-o",
        metavar="OUTPUT_JSON",
        default=None,
        help="合并结果输出路径（.json）。对应的 .md 文件会自动生成到相同目录。"
             "默认：log/reports/merged_report_<timestamp>.json",
    )
    parser.add_argument(
        "--no-markdown",
        action="store_true",
        help="跳过 Markdown 报告的生成，只写出 JSON",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    # Validate input files
    for path in args.input:
        if not os.path.exists(path):
            print(f"Error: File not found: {path}")
            sys.exit(1)

    # Load all results
    all_results: list[dict] = []
    for path in args.input:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            print(f"Error: {path} is not a JSON list — expected output from run_batch_test.py")
            sys.exit(1)
        all_results.extend(data)
        print(f"ℹ️  Loaded {len(data)} records from {path}")

    # Merge
    merged = merge_results(all_results)
    print(f"ℹ️  Merged into {len(merged)} unique (dataset, model, strategy) combinations "
          f"(weighted average by sample count)")

    # Determine output paths
    if args.output:
        json_path = args.output
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = os.path.join("log", "reports", f"merged_report_{ts}.json")

    md_path = json_path.replace(".json", ".md")

    # Write JSON
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    print(f"✅ Merged JSON saved to: {json_path}")

    # Write Markdown
    if not args.no_markdown:
        md_content = generate_markdown(merged, args.input)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        print(f"✅ Merged Markdown saved to: {md_path}")

    # Summary
    datasets = sorted({r.get("dataset", "") for r in merged if r.get("dataset")})
    models = sorted({r.get("model", "") for r in merged if r.get("model")})
    strategies = sorted({r.get("strategy", "") for r in merged if r.get("strategy")})
    print(f"\n📊 Merge summary:")
    print(f"  Total records : {len(merged)}")
    print(f"  Datasets      : {', '.join(datasets)}")
    print(f"  Models        : {', '.join(models)}")
    print(f"  Strategies    : {', '.join(strategies)}")


if __name__ == "__main__":
    main()
