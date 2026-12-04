"""LLM-judge failure attribution (Who&When / AgentErrorBench style, "all at once").

For every failed run in the given ground-truth plans, the judge reads the whole episode, which is rebuilt by
replaying the logged actions:
- the instruction;
- at each step, the page the agent saw (formatted as in its own prompt), its full response (reasoning + action)
  and the executed action;
- the outcome (what was bought and its score, or no purchase within the step limit).
It is asked for the decisive mistake, defined as in the ground truth: the earliest step where a different action,
with the agent then continuing as it normally does, would most likely have made the episode succeed. It also gives
a 0-10 score per step. --samples answers are drawn per run (n in one request, so the prompt is processed once).

Output: judge.jsonl, one row per run: idx, k, T, prompt length, and per sample the parsed decisive step (0-based;
None if unparsable), the per-step scores (None unless exactly T integers) and the raw text. Resumable.

Usage (OpenAI-compatible server running the judge): python llm_judge.py --model NAME --base-url URL
    --source EPISODES --plans GT_PLAN.json [...] --out DIR [--samples 3] [--dry-run]
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent import AgentState  # noqa: E402
from hcapo_score import outcome_text  # noqa: E402
from webshop_env import make_env  # noqa: E402

INTRO = (
    'You are reviewing a failed episode of an AI shopping agent in the WebShop simulator. At each step the agent '
    'reads a web page, reasons, and takes one action: search[...] or click[...]. The episode ends when it clicks '
    '"Buy Now" or after 15 steps. It succeeds only if it buys a product that meets every requirement of the '
    'instruction (score 1.00).')
QUESTION = (
    'Question: which step is the decisive mistake, i.e. the earliest step at which taking a different action '
    '(with the agent then continuing as it normally would) would most likely have made the episode succeed? '
    'Consider every step, including early searches and product choices, not only the last one.\n\n'
    'Think it through first. Then end your answer with exactly these two lines:\n'
    'Scores: <{T} comma-separated integers from 0 to 10, one per step: how likely changing that step would have '
    'rescued the episode>\n'
    'Decisive step: <a step number from 1 to {T}>')
STEP_RE = re.compile(r'decisive step\s*[:：]\s*\**\s*(\d+)', re.I)
SCORES_RE = re.compile(r'scores\s*[:：]\s*\**\s*([0-9][0-9 ,]*)', re.I)


def build_prompt(env, src):
    obs, _ = env.reset(session=src['idx'])
    state = AgentState(obs)
    parts = [INTRO, '', 'Instruction: ' + state.task, '']
    for t, s in enumerate(src['steps']):
        parts += ['### Step %d' % (t + 1), 'Page shown to the agent: ' + state.cur_obs,
                  "Agent's response: " + s['response'].strip(), 'Executed action: ' + s['action'], '']
        obs, _, done, _ = env.step(s['action'])
        if done:
            break
        state.record(s['action'], obs)
    parts += ['Outcome: ' + outcome_text(env, src), '', QUESTION.format(T=len(src['steps']))]
    return '\n'.join(parts)


def parse(text, T):
    tail = text.rsplit('</think>', 1)[-1]
    m = STEP_RE.findall(tail)
    step = int(m[-1]) - 1 if m and 1 <= int(m[-1]) <= T else None
    scores = None
    sm = SCORES_RE.findall(tail)
    if sm:
        xs = [int(x) for x in re.findall(r'\d+', sm[-1])]
        if len(xs) == T and all(0 <= x <= 10 for x in xs):
            scores = xs
    return step, scores


def ask(args, prompt):
    body = {'model': args.model, 'messages': [{'role': 'user', 'content': prompt}], 'n': args.samples,
            'temperature': args.temperature, 'top_p': args.top_p, 'top_k': args.top_k,
            'max_tokens': args.max_tokens, 'seed': args.seed}
    r = requests.post(f'{args.base_url}/chat/completions', json=body, timeout=3600)
    r.raise_for_status()
    d = r.json()
    return [{'text': c['message']['content'] or '', 'finish': c['finish_reason']} for c in d['choices']], d['usage']


def main(args):
    os.makedirs(args.out, exist_ok=True)
    src = {(e['idx'], e['k']): e for e in map(json.loads, open(args.source))}
    keys = sorted({(p['idx'], p['k']) for path in args.plans for p in json.load(open(path)) if p['kind'] != 'success'})
    out_path = os.path.join(args.out, 'judge.jsonl')
    done = set()
    if os.path.exists(out_path):
        good = [l for l in open(out_path).read().split('\n') if l.strip().endswith('}')]
        open(out_path, 'w').write(''.join(l + '\n' for l in good))
        done = {(r['idx'], r['k']) for r in map(json.loads, good)}
    env = make_env()
    jobs = [(k, build_prompt(env, src[k])) for k in keys if k not in done]
    lens = sorted(len(p) for _, p in jobs)
    print(f'{len(keys)} failed runs, {len(done)} already judged, {len(jobs)} to judge; prompt chars '
          f'median {lens[len(lens) // 2] if lens else 0}, max {lens[-1] if lens else 0}', flush=True)
    if args.dry_run:
        if jobs:
            open(os.path.join(args.out, 'example_prompt.txt'), 'w').write(jobs[0][1])
        return

    def run(job):
        k, prompt = job
        try:
            outs, usage = ask(args, prompt)
        except Exception as e:  # one bad request should not stop the batch; the run stays unjudged
            return k, None, str(e)[:300]
        T = len(src[k]['steps'])
        samples = []
        for o in outs:
            step, scores = parse(o['text'], T)
            samples.append({'decisive_step': step, 'scores': scores, 'finish': o['finish'], 'text': o['text']})
        return k, {'idx': k[0], 'k': k[1], 'T': T, 'prompt_chars': len(prompt), 'usage': usage,
                   'samples': samples}, None

    n_err = 0
    with open(out_path, 'a') as f, cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (k, row, err) in enumerate(pool.map(run, jobs)):
            if row is None:
                n_err += 1
                print(f'  error on {k}: {err}', flush=True)
                continue
            f.write(json.dumps(row) + '\n')
            f.flush()
            if (i + 1) % 10 == 0:
                print(f'[{i + 1}/{len(jobs)}]', flush=True)
    rows = [json.loads(l) for l in open(out_path)]
    ss = [s for r in rows for s in r['samples']]
    summary = {'model': args.model, 'samples': args.samples, 'temperature': args.temperature, 'top_p': args.top_p,
               'top_k': args.top_k, 'max_tokens': args.max_tokens, 'runs': len(rows), 'errors_last_session': n_err,
               'parsed_step': sum(s['decisive_step'] is not None for s in ss), 'parsed_scores': sum(
                   s['scores'] is not None for s in ss), 'answers': len(ss),
               'truncated': sum(s['finish'] == 'length' for s in ss),
               'prompt_tokens': sum(r['usage']['prompt_tokens'] for r in rows),
               'completion_tokens': sum(r['usage']['completion_tokens'] for r in rows)}
    json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='served model name of the judge')
    p.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--source', required=True, help='episodes.jsonl of the policy')
    p.add_argument('--plans', nargs='+', required=True, help='ground-truth plan.json files: their failed runs are judged')
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--temperature', type=float, default=0.6)  # Qwen3 thinking-mode recommendation
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument('--top-k', type=int, default=20)
    p.add_argument('--max-tokens', type=int, default=8192)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--dry-run', action='store_true', help='build the prompts, report their size, write one example')
    p.add_argument('--out', required=True)
    main(p.parse_args())
