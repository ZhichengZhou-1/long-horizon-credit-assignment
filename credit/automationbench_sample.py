"""Pick the AutomationBench pilot tasks: a seeded random sample per domain of the public set (run with the
AutomationBench venv). Writes tasks.txt (comma-separated names for auto-bench --tasks) and sample.json."""
import argparse
import collections
import json
import random
from pathlib import Path

from automationbench.scripts.eval import _task_name, get_combined_dataset

DOMAINS = ['sales', 'marketing', 'operations', 'support', 'finance', 'hr', 'simple']

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--per-domain', type=int, default=20)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
by = collections.defaultdict(list)
for row in get_combined_dataset(DOMAINS):
    by[_task_name(row).split('.')[0]].append(_task_name(row))
names = [n for d in DOMAINS for n in by[d]]
assert len(names) == len(set(names)), 'task names are not unique'
rng = random.Random(a.seed)
pick = {d: sorted(rng.sample(by[d], a.per_domain)) for d in DOMAINS}
a.out.mkdir(parents=True, exist_ok=True)
(a.out / 'tasks.txt').write_text(','.join(n for d in DOMAINS for n in pick[d]))
(a.out / 'sample.json').write_text(json.dumps(dict(seed=a.seed, per_domain=a.per_domain,
                                                   domain_sizes={d: len(by[d]) for d in DOMAINS}, tasks=pick), indent=1))
print({d: len(v) for d, v in pick.items()})
