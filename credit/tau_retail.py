"""tau-bench retail with local vLLM models (agent + simulated user): logged episodes, exact prefix replay, value curves.

Agent: tau-bench's tool-calling agent (tau_bench/agents/tool_calling_agent.py): system prompt = the retail wiki, the
first tool call of each message is executed, at most 30 agent steps. User: tau-bench's LLM user prompt
(LLMUserSimulationEnv). Both are local vLLM servers; every call has a fixed seed derived from its position.
restore(row, t) resets the environment and re-applies the first t logged agent actions, feeding the logged user
replies instead of sampling new ones, and checks every observation and the database hash. A continuation from s_t
samples the agent and the user afresh: the simulated user is part of the environment's randomness.

  pilot   episodes for --tasks (e.g. 0-114) x --trials, resumable; pilot_summary.json; replay check of every episode
  vcurve  V(s_t) at every agent step of failed runs, --draws per state (same files as credit/alfworld_value_curve.py,
          so analysis/alfworld_value_curve_report.py reads them)

Usage: python3 tau_retail.py pilot --tau-dir DIR --out DIR --agent-url URL --user-url URL [--tasks 0-114] [--trials 4]
       python3 tau_retail.py vcurve --tau-dir DIR --source PILOT_DIR --out DIR --agent-url URL --user-url URL [--runs 6]
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import types

import requests

MAX_STEPS = 30
_local = threading.local()


def stable_seed(*parts):
    return int(hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2 ** 31)


# Sampling: the models' own generation_config.json (Qwen2.5 Instruct: T 0.7, top_p 0.8, top_k 20, repetition
# penalty 1.05), set explicitly. With the full distribution (top_p 1, top_k off) the 7B agent drifted into garbled
# text in long turns, which a first pilot showed.
QWEN_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05)


class ContextOverflow(Exception):
    """The conversation no longer fits the model's context window (vLLM answers 400)."""


def chat(url, model, messages, seed, sampling, max_tokens, tools=None):
    if not hasattr(_local, 's'):
        _local.s = requests.Session()
    body = dict(model=model, messages=messages, seed=seed, max_tokens=max_tokens, **sampling)
    if tools:
        body.update(tools=tools, tool_choice='auto')
    for attempt in range(3):
        try:
            r = _local.s.post(url + '/chat/completions', json=body, timeout=900)
            if r.status_code == 400 and 'maximum context length' in r.text:
                raise ContextOverflow(r.text[:300])
            r.raise_for_status()
            return r.json()['choices'][0]['message']
        except ContextOverflow:
            raise
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)


def setup(tau_dir):
    try:
        import litellm  # noqa: F401
    except ImportError:  # tau_bench imports litellm at module level; the local models do not use it
        stub = types.ModuleType('litellm')
        stub.completion = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('litellm is not used here'))
        sys.modules['litellm'] = stub
    sys.path.insert(0, str(tau_dir))
    import tau_bench.envs.base as base
    import tau_bench.envs.retail.data as data
    from tau_bench.envs.user import BaseUserSimulationEnv, LLMUserSimulationEnv
    raw = {n: open(os.path.join(data.FOLDER_PATH, n + '.json')).read() for n in ('orders', 'products', 'users')}
    data.load_data = lambda: {n: json.loads(t) for n, t in raw.items()}  # same content, no file reads per reset
    import tau_bench.envs.retail.env as renv
    renv.load_data = data.load_data

    class LocalUser(BaseUserSimulationEnv):
        def __init__(self, cfg):
            self.cfg, self.messages, self.forced, self.seed_parts, self.calls = cfg, [], [], None, 0

        def generate(self):
            if self.forced:
                text = self.forced.pop(0)
            else:
                m = chat(self.cfg.user_url, 'user', self.messages, stable_seed(*self.seed_parts, 'u', len(self.messages)),
                         self.cfg.user_sampling, 512)
                text = m['content'] or ''
                self.calls += 1
            self.messages.append({'role': 'assistant', 'content': text})
            return text

        def reset(self, instruction=None):
            self.messages = [{'role': 'system', 'content': LLMUserSimulationEnv.build_system_prompt(self, instruction)},
                             {'role': 'user', 'content': 'Hi! How can I help you today?'}]
            return self.generate()

        def step(self, content):
            self.messages.append({'role': 'user', 'content': content})
            return self.generate()

        def get_total_cost(self):
            return 0.0

    base.load_user = lambda **kw: LocalUser(CFG)
    from tau_bench.types import Action, RESPOND_ACTION_NAME
    return renv.MockRetailDomainEnv, Action, RESPOND_ACTION_NAME


CFG = None


class Retail:
    def __init__(self, cfg):
        global CFG
        CFG = cfg
        self.cfg = cfg
        cfg.agent_sampling = dict(QWEN_SAMPLING, temperature=cfg.temperature)
        cfg.user_sampling = dict(QWEN_SAMPLING, temperature=cfg.user_temperature)
        self.Env, self.Action, self.RESPOND = setup(cfg.tau_dir)

    def env(self, task):
        return self.Env(user_strategy='llm', user_model='user', user_provider='local', task_split=self.cfg.split,
                        task_index=task)

    def act(self, env, messages, seed):
        m = chat(self.cfg.agent_url, 'agent', messages, seed, self.cfg.agent_sampling, 1024, tools=env.tools_info)
        msg = {'role': 'assistant', 'content': m.get('content')}
        calls = m.get('tool_calls') or []
        if calls and calls[0].get('function'):
            msg['tool_calls'] = calls[:1]
            fn = calls[0]['function']
            try:
                kwargs = json.loads(fn.get('arguments') or '{}')
                if not isinstance(kwargs, dict):
                    raise ValueError
            except ValueError:
                # invalid JSON: the tool answers with an error, and the message sent back must hold valid JSON
                kwargs = {'__unparsed__': fn.get('arguments')}
                msg['tool_calls'] = [dict(calls[0], function=dict(fn, arguments=json.dumps(kwargs)))]
            return msg, self.Action(name=fn['name'], kwargs=kwargs)
        return msg, self.Action(name=self.RESPOND, kwargs={'content': m.get('content') or ''})

    def extend(self, messages, msg, action, obs):
        if action.name != self.RESPOND:
            tc = msg['tool_calls'][0]
            messages += [msg, {'role': 'tool', 'tool_call_id': tc['id'], 'name': tc['function']['name'], 'content': obs}]
        else:
            messages += [msg, {'role': 'user', 'content': obs}]

    def run(self, env, messages, t0, seed_parts, row=None):
        """Agent steps t0.. until done or MAX_STEPS; returns (reward, agent calls, logged steps). A conversation that
        outgrows the agent's or the simulated user's context window ends with reward 0 and env.context_overflow set
        (True for the agent, 'user' for the user)."""
        steps = []
        for t in range(t0, MAX_STEPS):
            try:
                msg, action = self.act(env, messages, stable_seed(*seed_parts, 'a', t))
            except ContextOverflow:
                # The agent cannot continue; tau-bench's own runner scores an exception as reward 0 (run.py).
                env.context_overflow = True
                return 0.0, t - t0, steps
            try:
                res = env.step(action)
            except ContextOverflow:
                # The simulated user's window (16,384 tokens) is full; same rule as for the agent.
                env.context_overflow = 'user'
                return 0.0, t - t0 + 1, steps
            self.extend(messages, msg, action, res.observation)
            if row is not None:
                steps.append(dict(message=msg, action=action.model_dump(), obs=res.observation, done=res.done,
                                  source=res.info.source, hash=None if res.done else env.get_data_hash()))
            if res.done:
                return res.reward, t - t0 + 1, steps
        return 0.0, MAX_STEPS - t0, steps

    def episode(self, task, trial):
        env = self.env(task)
        env.user.seed_parts = (self.cfg.seed, 'ep', task, trial)
        obs = env.reset(task_index=task).observation
        messages = [{'role': 'system', 'content': env.wiki}, {'role': 'user', 'content': obs}]
        start = time.time()
        reward, calls, steps = self.run(env, messages, 0, (self.cfg.seed, 'ep', task, trial), row=True)
        return dict(task=task, k=trial, idx=task, initial=obs, steps=steps, reward=reward, won=reward == 1.0,
                    timeout=not (steps and steps[-1]['done']), agent_calls=calls, user_calls=env.user.calls,
                    seconds=time.time() - start)

    def restore(self, row, t, all_hashes=True):
        """State before agent step t+1. Observations are checked at every step; the database hash at every step, or
        (all_hashes=False, hashing is the slow part) only after the last replayed step."""
        env = self.env(row['task'])
        env.user.forced = [row['initial']] + [s['obs'] for s in row['steps'][:t] if s['action']['name'] == self.RESPOND]
        obs = env.reset(task_index=row['task']).observation
        if obs != row['initial']:
            raise ValueError('reset mismatch')
        messages = [{'role': 'system', 'content': env.wiki}, {'role': 'user', 'content': obs}]
        for j, s in enumerate(row['steps'][:t]):
            action = self.Action(**s['action'])
            res = env.step(action)
            check = s['hash'] and (all_hashes or j == t - 1)
            if res.observation != s['obs'] or res.done or (check and env.get_data_hash() != s['hash']):
                raise ValueError('replay mismatch at step %d of %s' % (j + 1, key(row)))
            self.extend(messages, s['message'], action, res.observation)
        if env.user.forced:
            raise ValueError('unused user replies')
        return env, messages

    def value_draw(self, row, t, rep, phase='vcurve'):
        env, messages = self.restore(row, t)
        parts = (self.cfg.seed, phase, row['task'], row['k'], t, rep)
        env.user.seed_parts = parts
        reward, calls, _ = self.run(env, messages, t, parts)
        return dict(key=key(row), t=t, rep=rep, calls=calls, user_calls=env.user.calls, won=reward == 1.0)


GARBLED = ('<|im_start|>', 'namename', '<tool_call>', '<|im_end|>')


def cmd_selftest(args):
    """Concurrent requests that share the long wiki prompt: no garbled text, greedy answers (nearly) identical."""
    rt = Retail(args)
    env = rt.env(0)
    msgs = [{'role': 'system', 'content': env.wiki},
            {'role': 'user', 'content': 'Hi, I want to return the headphones from my order #W2378156. My name is Yusuf Rossi, zip 19122.'}]
    jobs = [(i, dict(QWEN_SAMPLING, temperature=0.0) if i < 24 else args.agent_sampling) for i in range(48)]

    def one(job):
        i, sampling = job
        m = chat(args.agent_url, 'agent', msgs, i, sampling, 200, tools=env.tools_info)
        calls = [(c['function']['name'], c['function']['arguments']) for c in m.get('tool_calls') or []]
        return (m.get('content') or '') + json.dumps(calls)  # tool-call ids are random: left out
    with ThreadPoolExecutor(48) as ex:
        outs = list(ex.map(one, jobs))
    bad = [o for o in outs if any(g in o for g in GARBLED)]
    greedy = outs[:24]
    top = max(set(greedy), key=greedy.count)
    same = greedy.count(top)
    print('selftest: %d of 48 garbled; %d of 24 greedy answers identical; greedy answer: %s'
          % (len(bad), same, top[:300]), flush=True)
    if bad or same < 18:
        for o in bad[:3]:
            print('GARBLED:', o[:300], flush=True)
        raise SystemExit(1)


def key(row):
    return '%03d-%d' % (row['task'], row['k'])


def save(path, obj):
    tmp = path.with_name('%s.%d.%d.tmp' % (path.name, os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + '\n')
    tmp.replace(path)


def cmd_pilot(args):
    rt = Retail(args)
    lo, hi = map(int, args.tasks.split('-'))
    out = args.out
    (out / 'episodes').mkdir(parents=True, exist_ok=True)
    manifest = dict(model=args.agent_model, user_model=args.user_model, temperature=args.temperature,
                    user_temperature=args.user_temperature, agent_sampling=args.agent_sampling,
                    user_sampling=args.user_sampling, seed=args.seed, split=args.split, tasks=[lo, hi],
                    trials=args.trials, max_steps=MAX_STEPS, tau_bench_commit=args.tau_commit)
    mp = out / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise SystemExit('existing manifest differs')
    save(mp, manifest)

    def one(job):
        task, trial = job
        p = out / 'episodes' / ('%03d-%d.json' % (task, trial))
        if p.exists():
            return json.loads(p.read_text())
        try:
            row = rt.episode(task, trial)
        except Exception as e:
            print('FAILED %03d-%d %r' % (task, trial, e), flush=True)
            return None
        save(p, row)
        print('%s won=%s steps=%d user=%d %.0fs' % (key(row), row['won'], len(row['steps']), row['user_calls'],
                                                   row['seconds']), flush=True)
        return row

    jobs = [(t, k) for t in range(lo, hi + 1) for k in range(args.trials)]
    start = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(one, jobs) if r]
    # replay check: rebuild every episode up to its last step (no model calls)
    bad = 0
    for r in rows:
        try:
            rt.restore(r, len(r['steps']) - 1)
        except Exception as e:
            bad += 1
            print('replay check failed:', key(r), e, flush=True)
    by_task = defaultdict(list)
    for r in rows:
        by_task[r['task']].append(r['won'])
    summ = dict(n=len(rows), wins=sum(r['won'] for r in rows), success_rate=sum(r['won'] for r in rows) / max(1, len(rows)),
                failures_per_task={str(c): sum(1 for v in by_task.values() if len(v) == args.trials and
                                               sum(not x for x in v) == c) for c in range(args.trials + 1)},
                timeouts=sum(r['timeout'] for r in rows), mean_agent_steps=sum(len(r['steps']) for r in rows) / max(1, len(rows)),
                mean_user_calls=sum(r['user_calls'] for r in rows) / max(1, len(rows)),
                replay_check=dict(episodes=len(rows), mismatches=bad), seconds=time.time() - start)
    save(out / 'pilot_summary.json', summ)
    print(json.dumps(summ), flush=True)


def cmd_vcurve(args):
    man = json.loads((args.source / 'manifest.json').read_text())
    for name in ('temperature', 'user_temperature', 'seed', 'split'):
        setattr(args, name, man[name])
    rt = Retail(args)
    assert args.agent_sampling == man['agent_sampling'] and args.user_sampling == man['user_sampling']
    rows = [json.loads(p.read_text()) for p in sorted((args.source / 'episodes').glob('*.json'))]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r['task']].append(r)
    rng = random.Random(args.sample_seed)
    kinds = {'fail': [], 'mixed': []}
    for t in sorted(by_task):
        fails = [r for r in by_task[t] if not r['won']]
        if fails:
            kinds['fail' if len(fails) == len(by_task[t]) else 'mixed'].append(rng.choice(fails))
    for v in kinds.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < args.runs and (kinds['fail'] or kinds['mixed']):
        for kd in ('mixed', 'fail'):
            if kinds[kd] and len(picked) < args.runs:
                r = kinds[kd].pop()
                r['kind'] = kd
                picked.append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = dict(source=str(args.source), policy=man['model'], draws=args.draws, sample_seed=args.sample_seed,
                runs=[dict(key=key(r), kind=r['kind'], game=r['task'], steps=len(r['steps'])) for r in picked])
    mp = args.out / 'curve_manifest.json'
    if mp.exists() and json.loads(mp.read_text())['runs'] != spec['runs']:
        raise SystemExit('output belongs to another sample')
    save(mp, spec)
    i, n = map(int, args.shard.split('/'))
    mine = picked[i::n]
    done = defaultdict(set)
    for r in mine:
        p = args.out / ('%s.jsonl' % key(r))
        if p.exists():
            for line in p.read_text().splitlines():
                d = json.loads(line)
                done[d['key']].add((d['t'], d['rep']))
    work = [(r, t, rep) for r in mine for t in range(len(r['steps'])) for rep in range(args.draws)
            if (t, rep) not in done[key(r)]]
    print('shard %s: %d runs, %d draws to do' % (args.shard, len(mine), len(work)), flush=True)
    lock = threading.Lock()

    def one(job):
        r, t, rep = job
        try:
            d = rt.value_draw(r, t, rep)
        except Exception as e:
            print('FAILED %s t=%d rep=%d %r' % (key(r), t, rep, e), flush=True)
            return
        with lock, open(args.out / ('%s.jsonl' % d['key']), 'a') as f:
            f.write(json.dumps(d) + '\n')

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, work))
    print('shard %s done' % args.shard, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('pilot', 'vcurve', 'selftest'):
        s = sub.add_parser(name)
        s.add_argument('--tau-dir', type=Path, required=True)
        s.add_argument('--out', type=Path, required=True)
        s.add_argument('--agent-url', required=True)
        s.add_argument('--user-url', required=True)
        s.add_argument('--agent-model', default='Qwen2.5-7B-Instruct')
        s.add_argument('--user-model', default='Qwen2.5-32B-Instruct-AWQ')
        s.add_argument('--temperature', type=float, default=0.7)
        s.add_argument('--user-temperature', type=float, default=0.7)
        s.add_argument('--seed', type=int, default=0)
        s.add_argument('--split', default='test')
        s.add_argument('--workers', type=int, default=48)
        s.add_argument('--tau-commit', default='')
    sub.choices['pilot'].add_argument('--tasks', default='0-114')
    sub.choices['pilot'].add_argument('--trials', type=int, default=4)
    v = sub.choices['vcurve']
    v.add_argument('--source', type=Path, required=True)
    v.add_argument('--runs', type=int, default=6)
    v.add_argument('--draws', type=int, default=8)
    v.add_argument('--sample-seed', type=int, default=7)
    v.add_argument('--shard', default='0/1')
    a = p.parse_args()
    {'pilot': cmd_pilot, 'vcurve': cmd_vcurve, 'selftest': cmd_selftest}[a.cmd](a)
