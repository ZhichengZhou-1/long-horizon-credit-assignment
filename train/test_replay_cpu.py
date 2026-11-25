"""CPU test of replay credit inside verl-agent: real WebShop env workers and verl-agent's own rollout
loop, with a scripted random policy in place of the LLM.

Checks that every restored state reproduces the logged prompt token by token (with more branches per
goal seed than workers of that seed, so branches queue), that forced branches run, that the replay
rows have the batch's layout, and that the advantages land on the right rows after GRPO.
Run from the verl-agent root with its env: python /path/to/test_replay_cpu.py MODEL_PATH
"""
import copy
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from agent_system.environments import make_envs
from agent_system.multi_turn_rollout import TrajectoryCollector
from agent_system.replay import WebshopReplay
from agent_system.replay.webshop_replay import step_advantages

ACTIONS = re.compile(r"^'(search\[<your query>\]|click\[[^\n]*\])',$", flags=re.M)


class ScriptedPolicy:
    """Stands in for actor_rollout_wg: a random admissible action, in the <think>/<action> format."""
    world_size = 2

    def __init__(self, tokenizer, response_length, seed=0):
        self.tok, self.R, self.rng = tokenizer, response_length, np.random.RandomState(seed)

    def act(self, prompt):
        actions = ACTIONS.findall(prompt)
        a = actions[self.rng.randint(len(actions))] if actions else 'click[back to search]'
        if a.startswith('search'):
            task = re.search(r'Your task is to: (.*?)\.\n', prompt).group(1).split()
            a = 'search[' + ' '.join(self.rng.choice(task, size=min(4, len(task)), replace=False)) + ']'
        return f'<think>scripted</think><action>{a}</action>'

    def generate_sequences(self, batch):
        prompts, pmask = batch.batch['input_ids'], batch.batch['attention_mask']
        texts = [self.act(t) for t in self.tok.batch_decode(prompts, skip_special_tokens=True)]
        ids = [self.tok.encode(t)[:self.R] for t in texts]
        resp = torch.full((len(ids), self.R), self.tok.pad_token_id, dtype=torch.long)
        rmask = torch.zeros_like(resp)
        for i, x in enumerate(ids):
            resp[i, :len(x)], rmask[i, :len(x)] = torch.tensor(x), 1
        attn = torch.cat([pmask, rmask], dim=1)
        pos = torch.clamp(torch.cumsum(attn, dim=1) - 1, min=0)
        return DataProto.from_single_dict({'prompts': prompts, 'responses': resp,
                                           'input_ids': torch.cat([prompts, resp], dim=1),
                                           'attention_mask': attn, 'position_ids': pos})


def config(model):
    c = OmegaConf.load('verl/trainer/config/ppo_trainer.yaml')
    c.data.update(train_batch_size=4, val_batch_size=1, max_prompt_length=4096, max_response_length=64,
                  return_raw_chat=True)
    c.env.update(env_name='Webshop', max_steps=15, history_length=2, seed=0)
    c.env.rollout.n = 4
    c.algorithm.replay.update(enable=True, n_traj=4, max_states=2, n_cand=3, confirm=2, dump='/tmp/replay_dump_test.jsonl')
    c.actor_rollout_ref.model.path = model
    return c


def main(model):
    t0 = time.time()
    ray.init(num_cpus=4, include_dashboard=False)
    cfg = config(model)
    tok = AutoTokenizer.from_pretrained(model)
    envs, _ = make_envs(cfg)
    collector = TrajectoryCollector(config=cfg, tokenizer=tok)
    policy = ScriptedPolicy(tok, cfg.data.max_response_length)
    n = cfg.data.train_batch_size
    gen_batch = DataProto.from_single_dict({'input_ids': torch.zeros(n, 1, dtype=torch.long),
                                            'raw_prompt': np.array([None] * n, dtype=object),
                                            'data_source': np.array(['webshop'] * n, dtype=object)})
    batch = collector.multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=policy, envs=envs, is_train=True)
    print(f'rollout: {len(batch)} step rows, {len(set(batch.non_tensor_batch["traj_uid"]))} trajectories, '
          f'{time.time() - t0:.0f} s')

    if os.path.exists(cfg.algorithm.replay.dump):
        os.remove(cfg.algorithm.replay.dump)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches

    def branches(slots, *a):  # pretend the first round-1 branch succeeded, to exercise round 2
        orig_branches(slots, *a)
        if slots and slots[0]['force'] is None:
            slots[0]['won'] = True
    replay._branches = branches

    batch0 = copy.deepcopy(batch)
    n0 = len(batch)
    dtypes = {k: v.dtype for k, v in batch.non_tensor_batch.items()}
    batch, m = replay.run(batch, policy, {})
    print({k: v for k, v in m.items()})
    for src, got in replay.mismatches[:3]:
        a, b = tok.decode(src, skip_special_tokens=True), tok.decode(got, skip_special_tokens=True)
        j = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f'--- prompt mismatch at char {j} of {len(a)} / {len(b)}\nlogged:   ...{a[max(0, j - 300):j + 300]!r}\n'
              f'restored: ...{b[max(0, j - 300):j + 300]!r}')
    assert m['replay/states'] > 0 and m['replay/restore_fail'] == 0, 'restore did not reproduce the logged prompt'
    assert m['replay/rows_added'] == m['replay/states'] * cfg.algorithm.replay.n_cand
    assert m['replay/branches'] >= m['replay/states'] * cfg.algorithm.replay.n_cand + cfg.algorithm.replay.confirm
    assert len(batch) == n0 + m['replay/rows_added']
    nt = batch.non_tensor_batch
    assert all(v.dtype == dtypes[k] for k, v in nt.items() if k in dtypes), 'replay rows changed a column dtype'
    bad = [k for k in dtypes if {type(x) for x in nt[k][n0:]} - {type(x) for x in nt[k][:n0]}]
    assert not bad, 'replay rows have other element types: ' + '; '.join(
        f'{k} logged {sorted({type(x).__name__ for x in nt[k][:n0]})} replay {sorted({type(x).__name__ for x in nt[k][n0:]})}'
        for k in bad)
    for i in range(len(batch)):  # what apply_invalid_action_penalty does to each row
        nt['is_action_valid'][i].astype(np.float32)

    # GRPO as in the trainer, then the replay advantages
    R = cfg.data.max_response_length
    mask = batch.batch['attention_mask'][:, -R:].float()
    last = mask.sum(-1).long() - 1
    scores = torch.zeros_like(mask)
    scores[torch.arange(len(batch)), last] = torch.tensor([float(x) for x in nt['episode_rewards']])
    adv, _ = compute_grpo_outcome_advantage(scores, mask, nt['uid'], nt['traj_uid'])
    batch.batch['advantages'], batch.batch['response_mask'] = adv.clone(), mask
    batch = replay.apply(batch)
    for i in range(len(batch)):
        want = adv[i]
        if nt['replay_key'][i]:
            v = float(nt['replay_adv'][i]) * mask[i]
            want = v if nt['replay_row'][i] else adv[i] + v
        assert torch.allclose(batch.batch['advantages'][i], want)
    keyed = [i for i in range(n0) if nt['replay_key'][i]]
    assert len(keyed) == m['replay/states']
    assert np.allclose(step_advantages([0, 0, 0]), 0) and step_advantages([0, 1, 1, 0])[1] > 0
    d = [json.loads(x) for x in open(cfg.algorithm.replay.dump)]
    assert len(d) == m['replay/states'] and all(len(x['cands']) == cfg.algorithm.replay.n_cand for x in d)
    print('dump example:', json.dumps(d[0])[:600])
    print(f'default options OK: {len(keyed)} replayed states, {int(m["replay/rows_added"])} rows added, '
          f'{time.time() - t0:.0f} s')

    # credit=product, min_samples, drop_zero on the same rollout
    os.remove(cfg.algorithm.replay.dump)
    cfg.algorithm.replay.update(credit='product', min_samples=3, drop_zero=True)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches
    replay._branches = branches
    batch, m = replay.run(batch0, policy, {})
    print({k: v for k, v in m.items()})
    nt = batch.non_tensor_batch
    assert m['replay/restore_fail'] == 0 and len(batch) == n0 + m['replay/rows_added']
    assert all(float(x) != 0 for x in nt['replay_adv'][n0:]), 'drop_zero added a zero-advantage row'
    d = [json.loads(x) for x in open(cfg.algorithm.replay.dump)]
    succ = [x for x in d if any(w for o in x['outcomes'].values() for w in o)]
    assert succ and all(len(o) >= 3 for x in succ for o in x['outcomes'].values()), 'min_samples not met'
    for x in d:  # product credit: a branch that ended on a winning product counts as a success
        won = {p for a in x['outcomes'] for w, p in zip(x['outcomes'][a], x['products'][a]) if w and p}
        for a in x['outcomes']:
            want = np.mean([bool(w) or p in won for w, p in zip(x['outcomes'][a], x['products'][a])])
            assert abs(x['q'][a] - want) < 1e-9
    print(f'OK: {len(succ)} states with a success, {int(m["replay/rows_added"])} rows added, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)  # do not wait for the Ray env workers to shut down
