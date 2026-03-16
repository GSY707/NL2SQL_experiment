"""Quick script to generate a report from existing experiment logs with re-evaluation."""
import json
import os
import sys
import glob
import yaml
import logging
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.data_loader.factory import DataLoaderFactory
from src.evaluator.evaluator import Evaluator

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

SEED = 42
all_datasets = ["spider", "bird", "cosql"]
all_strategies = [
    "baseline_direct", "baseline_fewshot", "self_correction",
    "fewshot_pro", "workflow", "agent", "vanna",
]
all_models = [
    "deepseek-chat", "gpt-4o-mini", "gemini-2.0-flash-lite", "gemini-2.0-flash",
    "gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "LongCat-Flash-Lite",
    "LongCat-Flash-Chat", "LongCat-Flash-Thinking", "LongCat-Flash-Thinking-2601",
]

# Load configs
with open("path.yaml", "r", encoding="utf-8") as f:
    path_config = yaml.safe_load(f)
with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Pre-load all dataset samples and create evaluator
evaluator = Evaluator(path_config)
dataset_samples = {}
for ds in all_datasets:
    print(f"Loading {ds} samples...")
    bundle = DataLoaderFactory.load_dataset(ds, path_config, config, apply_sampling=False)
    dataset_samples[ds] = bundle.samples
    print(f"  Loaded {len(bundle.samples)} samples")

results = []
log_dir = "log/experiments"

log_files = sorted(glob.glob(os.path.join(log_dir, "*_20260305.jsonl")))
print(f"\nEvaluating {len(log_files)} log files...")

for idx, f in enumerate(log_files):
    fname = os.path.basename(f)
    base = fname.replace("_20260305.jsonl", "")

    found_ds = None
    for ds in all_datasets:
        if base.startswith(ds + "_"):
            found_ds = ds
            break
    if not found_ds:
        continue

    rest = base[len(found_ds) + 1:]

    found_strat = None
    for st in all_strategies:
        if rest.startswith(st + "_"):
            found_strat = st
            break
    if not found_strat:
        continue

    model_name = rest[len(found_strat) + 1:]

    # Read log and aggregate tokens
    total_in = 0
    total_out = 0
    records = []
    with open(f, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append(rec)
                metrics = rec.get("output", {}).get("metrics", {})
                total_in += metrics.get("total_input_tokens", 0)
                total_out += metrics.get("total_output_tokens", 0)
            except Exception:
                continue

    total_samples = len(records)
    completed = sum(1 for r in records if r.get("output", {}).get("predicted_sql"))
    failed = total_samples - completed

    # Run evaluation
    exec_acc = None
    by_difficulty = {}
    try:
        samples = dataset_samples[found_ds]
        eval_summary = evaluator.evaluate_from_log(f, samples)
        exec_acc = eval_summary.execution_accuracy
        by_difficulty = eval_summary.by_difficulty or {}
    except Exception as e:
        pass  # Skip evaluation errors silently

    status_char = "✓" if exec_acc is not None else "✗"
    acc_str = f"{exec_acc:.2%}" if exec_acc is not None else "N/A"
    print(f"  [{idx+1}/{len(log_files)}] {status_char} {found_ds}/{found_strat}/{model_name} -> {acc_str}")

    results.append({
        "dataset": found_ds,
        "strategy": found_strat,
        "model": model_name,
        "status": "completed",
        "total": total_samples,
        "completed": completed,
        "failed": failed,
        "execution_accuracy": exec_acc,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "by_difficulty": by_difficulty,
    })

print(f"Parsed {len(results)} experiment results")
ds_set = sorted(set(r["dataset"] for r in results))
st_set = sorted(set(r["strategy"] for r in results))
md_set = sorted(set(r["model"] for r in results))
print(f"Datasets: {ds_set}")
print(f"Strategies: {st_set}")
print(f"Models: {md_set}")
completed_count = sum(1 for r in results if r["execution_accuracy"] is not None)
print(f"With eval results: {completed_count}, Without: {len(results) - completed_count}")

# Generate report
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
strategies = all_strategies
datasets = all_datasets

lines = [
    "# NL2SQL 端到端测试报告 (210实验全量)",
    "",
    f"**生成时间**: {timestamp}",
    f"**策略**: {', '.join(strategies)}",
    f"**模型**: {', '.join(all_models)}",
    f"**每难度采样数**: 3 per difficulty (随机种子: {SEED})",
    f"**总实验数**: {len(results)}",
    "",
    "## 总览",
    "",
    "| 数据集 | 策略 | 模型 | 样本数 | 完成数 | 执行准确率 | Input Tokens | Output Tokens | 状态 |",
    "|--------|------|------|--------|--------|-----------|-------------|--------------|------|",
]

for r in sorted(results, key=lambda x: (x["dataset"], x["strategy"], x["model"])):
    exec_acc = f"{r['execution_accuracy']:.2%}" if r.get("execution_accuracy") is not None else "N/A"
    in_tok = f"{r.get('total_input_tokens', 0):,}"
    out_tok = f"{r.get('total_output_tokens', 0):,}"
    status = "✅" if r.get("execution_accuracy") is not None else "⚠️"
    lines.append(
        f"| {r['dataset']} | {r['strategy']} | {r['model']} "
        f"| {r.get('total', '?')} | {r.get('completed', '?')} "
        f"| {exec_acc} | {in_tok} | {out_tok} | {status} |"
    )

# Per-dataset summary
lines.extend(["", "## 按数据集汇总", ""])

for dataset in datasets:
    dataset_results = [r for r in results if r["dataset"] == dataset and r.get("execution_accuracy") is not None]
    if not dataset_results:
        continue

    lines.append(f"### {dataset.upper()}")
    lines.append("")
    lines.append("| 策略 | 模型 | 执行准确率 | 样本数 | Input Tokens | Output Tokens |")
    lines.append("|------|------|-----------|--------|-------------|--------------|")
    for r in sorted(dataset_results, key=lambda x: (x["strategy"], x["model"])):
        exec_acc = f"{r['execution_accuracy']:.2%}" if r.get("execution_accuracy") is not None else "N/A"
        in_tok = f"{r.get('total_input_tokens', 0):,}"
        out_tok = f"{r.get('total_output_tokens', 0):,}"
        lines.append(
            f"| {r['strategy']} | {r['model']} | {exec_acc} "
            f"| {r.get('total', '?')} | {in_tok} | {out_tok} |"
        )
    lines.append("")

# Model ranking
lines.extend(["## 模型排名 (按平均执行准确率)", ""])
model_scores = {}
for r in results:
    if r.get("execution_accuracy") is not None:
        model = r["model"]
        if model not in model_scores:
            model_scores[model] = []
        model_scores[model].append(r["execution_accuracy"])

lines.append("| 排名 | 模型 | 平均执行准确率 | 实验数 |")
lines.append("|------|------|---------------|--------|")
ranked = sorted(model_scores.items(), key=lambda x: -sum(x[1]) / len(x[1]))
for i, (model, scores) in enumerate(ranked, 1):
    avg = sum(scores) / len(scores)
    lines.append(f"| {i} | {model} | {avg:.2%} | {len(scores)} |")
lines.append("")

# Strategy ranking
lines.extend(["## 策略排名 (按平均执行准确率)", ""])
strat_scores = {}
for r in results:
    if r.get("execution_accuracy") is not None:
        strat = r["strategy"]
        if strat not in strat_scores:
            strat_scores[strat] = []
        strat_scores[strat].append(r["execution_accuracy"])

lines.append("| 排名 | 策略 | 平均执行准确率 | 实验数 |")
lines.append("|------|------|---------------|--------|")
ranked_strats = sorted(strat_scores.items(), key=lambda x: -sum(x[1]) / len(x[1]))
for i, (strat, scores) in enumerate(ranked_strats, 1):
    avg = sum(scores) / len(scores)
    lines.append(f"| {i} | {strat} | {avg:.2%} | {len(scores)} |")
lines.append("")

# Token usage summary
lines.extend(["## Token 开销汇总", ""])
grand_in = sum(r.get("total_input_tokens", 0) for r in results)
grand_out = sum(r.get("total_output_tokens", 0) for r in results)
lines.append(f"**总 Input Tokens**: {grand_in:,}")
lines.append(f"**总 Output Tokens**: {grand_out:,}")
lines.append(f"**总 Tokens**: {grand_in + grand_out:,}")
lines.append("")

# Per-provider token summary
lines.append("| Provider | Input Tokens | Output Tokens | Total Tokens |")
lines.append("|----------|-------------|--------------|-------------|")
provider_tokens = {}
for r in results:
    model = r["model"].lower()
    if "longcat" in model:
        prov = "LongCat"
    elif "gemini" in model:
        prov = "Gemini"
    elif "deepseek" in model:
        prov = "DeepSeek"
    else:
        prov = "VectorEngine"
    if prov not in provider_tokens:
        provider_tokens[prov] = [0, 0]
    provider_tokens[prov][0] += r.get("total_input_tokens", 0)
    provider_tokens[prov][1] += r.get("total_output_tokens", 0)

for prov, (pin, pout) in sorted(provider_tokens.items()):
    lines.append(f"| {prov} | {pin:,} | {pout:,} | {pin + pout:,} |")
lines.append("")

# Write report
report_content = "\n".join(lines)
report_path = f"log/reports/e2e_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
os.makedirs(os.path.dirname(report_path), exist_ok=True)
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_content)

json_path = report_path.replace(".md", ".json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nReport saved to {report_path}")
print(f"JSON saved to {json_path}")
