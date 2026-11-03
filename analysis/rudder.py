"""RUDDER-style baseline: learn to predict the final score from the step sequence, then credit each
step with the change in prediction it causes (return decomposition, Arjona-Medina et al. 2019).

Model: step embeddings (step_features.py) -> linear -> LSTM -> predicted final score g_t after each
step. Trained with MSE to the episode's final score at every step (the last step weighted most).
Contribution of step t: c_t = g_t - g_{t-1}, with g_{-1} = mean score of the training set.
The step blamed for a failure is the one with the most negative c_t.
Cross-fitted: goals are split into K folds and every episode is scored by a model that never saw
its goal, so the predictor cannot memorise the trajectories it is asked to explain.

Usage (vllm env python; CPU is enough for the logged episodes, use a GPU with --seqs):
  python rudder.py --data STEPS1.jsonl:FEATS1.npy [--data ...] --out rudder.jsonl
  python rudder.py --seqs OUT.seqs.jsonl:OUT_FEATS.npy [...] --score-src gigpo7b_t1.0 --out rudder.jsonl
    (dump_branch_steps.py: logged episodes plus every replay continuation as training trajectories)
Output: one line per step of every scored episode: {src, idx, k, t, g, contrib, reward}.
"""
import argparse
import collections
import json
import random
import statistics

import numpy as np
import torch
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1))
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        y, _ = self.lstm(self.proj(x))
        return self.head(y).squeeze(-1)


def load():
    """-> (episodes {key: {idx, reward, rows}}, feature matrix); rows index the matrix."""
    eps, mats, off = collections.OrderedDict(), [], 0
    for spec in args.data:  # one line per step
        steps_path, feat_path = spec.split(':')
        mats.append(np.load(feat_path))
        for i, line in enumerate(open(steps_path)):
            s = json.loads(line)
            e = eps.setdefault((s['src'], s['idx'], s['k']), {'idx': s['idx'], 'reward': s['reward'], 'rows': []})
            e['rows'].append(off + i)
        off += len(mats[-1])
    for spec in args.seqs:  # one line per trajectory, steps index the deduplicated texts
        seqs_path, feat_path = spec.split(':')
        mats.append(np.load(feat_path))
        for line in open(seqs_path):
            s = json.loads(line)
            key = (s['src'], s['idx'], s['k']) if s['src'] != 'branch' else ('branch', s['idx'], len(eps))
            eps[key] = {'idx': s['idx'], 'reward': s['reward'], 'rows': [off + i for i in s['steps']]}
        off += len(mats[-1])
    return eps, torch.from_numpy(np.concatenate(mats)).to(DEV)  # float16, converted per batch


def batches(keys, eps, feats, bs, rng):
    keys = list(keys)
    rng.shuffle(keys)
    for i in range(0, len(keys), bs):
        chunk = keys[i:i + bs]
        L = max(len(eps[k]['rows']) for k in chunk)
        rows = torch.zeros(len(chunk), L, dtype=torch.long)
        mask = torch.zeros(len(chunk), L)
        for j, k in enumerate(chunk):
            n = len(eps[k]['rows'])
            rows[j, :n] = torch.tensor(eps[k]['rows'])
            mask[j, :n] = 1
            mask[j, n - 1] = 1 + args.last_weight  # the final prediction is what RUDDER needs right
        y = torch.tensor([eps[k]['reward'] for k in chunk], dtype=torch.float32)
        yield feats[rows.to(DEV)].float(), mask.to(DEV), y.to(DEV)


def train(keys, eps, feats, rng):
    torch.manual_seed(rng.randrange(1 << 30))
    model = Predictor(feats.shape[1], args.hidden).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    for _ in range(args.epochs):
        model.train()
        for x, mask, y in batches(keys, eps, feats, args.bs, rng):
            g = model(x)
            loss = (mask * (g - y[:, None]) ** 2).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def main():
    rng = random.Random(args.seed)
    eps, feats = load()
    scored = lambda k: not args.score_src or k[0] in args.score_src  # noqa: E731
    goals = sorted({e['idx'] for e in eps.values()})
    rng.shuffle(goals)
    fold = {g: i % args.folds for i, g in enumerate(goals)}
    out, mse_last, mse_base = [], [], []
    for f in range(args.folds):
        tr = [k for k, e in eps.items() if fold[e['idx']] != f]
        te = [k for k, e in eps.items() if fold[e['idx']] == f and scored(k)]
        base = statistics.mean(eps[k]['reward'] for k in tr)
        model = train(tr, eps, feats, rng)
        with torch.no_grad():
            for k in te:
                g = model(feats[eps[k]['rows']][None].float())[0].tolist()
                prev = [base] + g[:-1]
                mse_last.append((g[-1] - eps[k]['reward']) ** 2)
                mse_base.append((base - eps[k]['reward']) ** 2)
                for t, (gt, gp) in enumerate(zip(g, prev)):
                    out.append({'src': k[0], 'idx': k[1], 'k': k[2], 't': t, 'g': round(gt, 4),
                                'contrib': round(gt - gp, 4), 'reward': eps[k]['reward']})
        print(f'fold {f}: train {len(tr)} episodes, held out {len(te)}', flush=True)
    with open(args.out, 'w') as f:
        for r in out:
            f.write(json.dumps(r) + '\n')
    print(f'{len(eps)} training trajectories, {len(goals)} goals, {args.folds} folds; '
          f'{len(mse_last)} scored, held-out MSE of the final prediction '
          f'{statistics.mean(mse_last):.4f} vs predicting the training mean {statistics.mean(mse_base):.4f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', action='append', default=[], help='STEPS.jsonl:FEATURES.npy (repeatable)')
    p.add_argument('--seqs', action='append', default=[], help='SEQS.jsonl:FEATURES.npy from dump_branch_steps.py')
    p.add_argument('--score-src', nargs='*', help='only score (and report) episodes of these sources')
    p.add_argument('--out', required=True)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--last-weight', type=float, default=4.0)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    main()
