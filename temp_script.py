import json

def load_metrics(path):
    results = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            m = r['output']['metrics']
            results.append({
                'id': r['sample_id'],
                'db_id': r['db_id'],
                'in_tokens': m['total_input_tokens'],
                'out_tokens': m['total_output_tokens'],
                'calls': m['api_calls'],
                'time': m['execution_time_ms'],
                'status': r['output']['status'],
            })
    return results

optimized_10 = load_metrics('log/experiments/spider_agent_multi_role_deepseek-v3.2_20260316.jsonl')

print("=== 10-SAMPLE OPTIMIZED RUN DETAILS ===")
print(f"{'Sample':<20} {'DB':<30} {'In':>6} {'Out':>5} {'Calls':>5} {'Time':>8} {'Status'}")
print("-" * 95)
tot_in, tot_out, tot_calls = 0, 0, 0
for r in optimized_10:
    print(f"{r['id']:<20} {r['db_id']:<30} {r['in_tokens']:>6} {r['out_tokens']:>5} {r['calls']:>5} {r['time']:>7}ms {r['status']}")
    tot_in += r['in_tokens']
    tot_out += r['out_tokens']
    tot_calls += r['calls']

print("-" * 95)
print(f"{'TOTAL':<20} {'':<30} {tot_in:>6} {tot_out:>5} {tot_calls:>5}")
print(f"{'AVG/sample':<20} {'':<30} {tot_in/10:>6.0f} {tot_out/10:>5.0f} {tot_calls/10:>5.1f}")
print()

# 3-sample comparison
baseline_3 = load_metrics('log/experiments/spider_agent_multi_role_deepseek-v3.2_20260316_baseline.jsonl')
optimized_3 = load_metrics('log/experiments/spider_agent_multi_role_deepseek-v3.2_20260316_optimized_v2.jsonl')

b_in = sum(r['in_tokens'] for r in baseline_3)
b_out = sum(r['out_tokens'] for r in baseline_3)
b_calls = sum(r['calls'] for r in baseline_3)
o_in = sum(r['in_tokens'] for r in optimized_3)
o_out = sum(r['out_tokens'] for r in optimized_3)
o_calls = sum(r['calls'] for r in optimized_3)

print("=== 3-SAMPLE A/B COMPARISON ===")
print(f"  Metric           Baseline    Optimized    Change")
print(f"  Input tokens:    {b_in:>8}    {o_in:>8}    {(1-o_in/b_in)*100:+.1f}%")
print(f"  Output tokens:   {b_out:>8}    {o_out:>8}    {(1-o_out/b_out)*100:+.1f}%")
print(f"  Total tokens:    {b_in+b_out:>8}    {o_in+o_out:>8}    {(1-(o_in+o_out)/(b_in+b_out))*100:+.1f}%")
print(f"  API calls:       {b_calls:>8}    {o_calls:>8}    {(1-o_calls/b_calls)*100:+.1f}%")
print(f"  Avg in/sample:   {b_in/3:>8.0f}    {o_in/3:>8.0f}")
