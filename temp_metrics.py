import json

def load_metrics(path):
    results = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            m = r['output']['metrics']
            results.append({
                'id': r['sample_id'],
                'in_tokens': m['total_input_tokens'],
                'out_tokens': m['total_output_tokens'],
                'calls': m['api_calls'],
                'time': m['execution_time_ms'],
            })
    return results

baseline = load_metrics('log/experiments/spider_agent_multi_role_deepseek-v3.2_20260316_baseline.jsonl')
optimized = load_metrics('log/experiments/spider_agent_multi_role_deepseek-v3.2_20260316.jsonl')

print("=== BASELINE ===")
tot_in_b, tot_out_b = 0, 0
for r in baseline:
    label = r['id']
    print(f"  {label}: in={r['in_tokens']:5d}  out={r['out_tokens']:4d}  calls={r['calls']}  time={r['time']}ms")
    tot_in_b += r['in_tokens']
    tot_out_b += r['out_tokens']
print(f"  TOTAL: in={tot_in_b}  out={tot_out_b}")

print()
print("=== OPTIMIZED ===")
tot_in_o, tot_out_o = 0, 0
for r in optimized:
    label = r['id']
    print(f"  {label}: in={r['in_tokens']:5d}  out={r['out_tokens']:4d}  calls={r['calls']}  time={r['time']}ms")
    tot_in_o += r['in_tokens']
    tot_out_o += r['out_tokens']
print(f"  TOTAL: in={tot_in_o}  out={tot_out_o}")

print()
print("=== COMPARISON ===")
in_pct = (1 - tot_in_o / tot_in_b) * 100 if tot_in_b else 0
out_pct = (1 - tot_out_o / tot_out_b) * 100 if tot_out_b else 0
total_b = tot_in_b + tot_out_b
total_o = tot_in_o + tot_out_o
total_pct = (1 - total_o / total_b) * 100 if total_b else 0
print(f"  Input tokens:  {tot_in_b} -> {tot_in_o}  (reduction: {in_pct:.1f}%)")
print(f"  Output tokens: {tot_out_b} -> {tot_out_o}  (reduction: {out_pct:.1f}%)")
print(f"  Total tokens:  {total_b} -> {total_o}  (reduction: {total_pct:.1f}%)")
