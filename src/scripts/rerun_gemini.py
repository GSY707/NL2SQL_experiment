"""Re-run only gemini experiments with fixed SQL extractor."""
import sys, os, time, json, logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.runner.experiment_runner import ExperimentRunner
from src.runner.config import ExperimentConfig

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

runner = ExperimentRunner('config.yaml', 'path.yaml')
results = []

for ds in ['spider', 'bird', 'cosql']:
    print(f'\n--- {ds} / gemini-2.0-flash-lite ---')
    config = ExperimentConfig(
        dataset=ds,
        strategy='baseline_direct',
        model='gemini-2.0-flash-lite',
        n_per_difficulty=100,
        seed=42,
        max_retries=3,
        timeout_per_sample=120,
        resume=True,
        auto_evaluate=True
    )
    summary = runner.run(config)
    eval_data = summary.get('evaluation', {})
    r = {
        'dataset': ds,
        'model': 'gemini-2.0-flash-lite',
        'exec_acc': eval_data.get('execution_accuracy'),
        'by_difficulty': eval_data.get('by_difficulty', {})
    }
    results.append(r)
    print(f'  => Exec Acc: {r["exec_acc"]}')

print('\n=== Gemini Re-run Results ===')
for r in results:
    acc = f"{r['exec_acc']:.2%}" if r['exec_acc'] is not None else "N/A"
    print(f"  {r['dataset']}: {acc}")
    for diff, metrics in sorted(r.get('by_difficulty', {}).items()):
        print(f"    {diff}: {metrics.get('execution_accuracy', 0):.2%} ({metrics.get('evaluated', '?')}/{metrics.get('count', '?')})")
