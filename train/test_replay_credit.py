"""CPU regression tests. Run with verl-agent on PYTHONPATH and QWEN_TOKENIZER set to a local tokenizer."""
import importlib
import os
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.utils.dataset.rl_dataset import collate_fn

local_files = Path(__file__).with_name('verl-agent-r5-files')
package = 'verl-agent-r5-files' if local_files.is_dir() else 'agent_system.replay'
replay_module = importlib.import_module(package + '.webshop_replay')
SEARCH, WRONG, RIGHT = 'search[blue mug]', 'click[b012345678]', 'click[b011111111]'
PAGE = f"Your admissible actions of the current situation are:\n['{WRONG}',\n'{RIGHT}',\n]."


class CreditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(os.environ['QWEN_TOKENIZER'], local_files_only=True)

    def row(self, act, uid, traj, step, reward):
        prompts = torch.tensor(self.tok.encode(PAGE))
        ids = self.tok.encode(f'<think>reason</think><action>{act}</action> extra') + [self.tok.eos_token_id]
        responses = torch.full((64,), self.tok.pad_token_id)
        responses[:len(ids)] = torch.tensor(ids)
        attn = torch.cat([torch.ones_like(prompts), torch.arange(64) < len(ids)])
        return dict(prompts=prompts, responses=responses, attention_mask=attn, input_ids=torch.cat([prompts, responses]),
                    position_ids=torch.arange(len(attn)), uid=uid, traj_uid=traj, step_idx=step, episode_rewards=reward,
                    env_action=act, is_action_valid=np.bool_(True), goal_seed=1, goal_idx=2, data_source='webshop',
                    anchor_obs=PAGE, active_masks=True, rewards=0.)

    def experiment(self, mode, budget=512, confirm_wins=True):
        rows = [self.row(SEARCH, 'mixed', 'failed', 0, 0.), self.row(WRONG, 'mixed', 'failed', 1, 0.),
                self.row('click[buy now]', 'mixed', 'failed', 2, 0.), self.row(RIGHT, 'mixed', 'won', 0, 10.),
                self.row(WRONG, 'allfail', 'other', 0, 0.)]
        batch = DataProto.from_single_dict(collate_fn(rows))
        replay = replay_module.WebshopReplay.__new__(replay_module.WebshopReplay)
        replay.tokenizer, replay.max_steps, replay.calls = self.tok, 5, 0
        replay.rng = np.random.RandomState(0)
        replay.cfg = OmegaConf.create(dict(combine=mode, n_traj=4, n_cand=1 if mode == 'pair' else 5,
            max_states=1 if mode == 'pair' else 3, confirm=4 if mode == 'pair' else 3, enum_products=10,
            pair_call_budget=budget, mixed_only=True, tree=False, credit='won', logged_sample=False, norm='mean',
            step_advantage_w=1., min_samples=4, base='all', drop_zero=True, enum_topup=False, forced_rows=True,
            mix_rows=True, zero_after_flip=mode == 'add', forced_action_only=True))
        schedule = []

        def scripted(slots, actor, meta, stats):
            schedule.append([(s['state']['row'], s['force']) for s in slots])
            for s in slots:
                row = rows[s['state']['row']]
                act = s['force'] or row['env_action']
                win = act in (SEARCH, RIGHT) and (len(schedule) == 1 or confirm_wins)
                s.update(first_act=act, valid=True, bad=False, won=win, records=[('', act)],
                         later=[], row=row)
                stats['llm_calls'] += 1
        replay._branches = scripted
        batch, metrics = replay.run(batch, None, {})
        # The trainer can reorder rows before computing advantages.
        batch.reorder(torch.arange(len(batch) - 1, -1, -1))
        meta = batch.non_tensor_batch
        mask = batch.batch['attention_mask'][:, -64:].float()
        scores = torch.zeros_like(mask)
        scores[torch.arange(len(mask)), mask.sum(1).long() - 1] = torch.tensor(meta['episode_rewards'].astype(float)).float()
        adv, _ = compute_grpo_outcome_advantage(scores, mask, meta['uid'], meta['traj_uid'])
        batch.batch['advantages'], batch.batch['response_mask'] = adv.clone(), mask
        replay.apply(batch)
        return batch, adv, metrics, schedule

    def test_mixed_same_branches_and_rows(self):
        ctrl, _, _, schedule = self.experiment('add')
        batch, old, metrics, actual = self.experiment('redistribute')
        self.assertEqual(schedule, actual)
        meta = batch.non_tensor_batch
        self.assertEqual(list(ctrl.non_tensor_batch['env_action']), list(meta['env_action']))
        self.assertEqual(metrics['replay/evidence_recipient'], 1)
        self.assertEqual(metrics['replay/evidence_donor'], 1)
        delta = batch.batch['advantages'] - old
        for i, op in enumerate(meta['replay_op']):
            if meta['replay_row'][i]:
                torch.testing.assert_close(batch.batch['advantages'][i], ctrl.batch['advantages'][i])
                continue
            if op in ('donor', 'recipient'):
                left, right = meta['replay_from'][i], meta['replay_to'][i]
                self.assertTrue(torch.all(delta[i, left:right] * (1 if op == 'donor' else -1) > 0))
                self.assertTrue(torch.all(delta[i].abs() <= old[i].abs() + 1e-6))
                self.assertTrue(torch.all(delta[i, :left] == 0) and torch.all(delta[i, right:] == 0))
            else:
                self.assertTrue(torch.all(delta[i] == 0))
        self.assertAlmostEqual(float(delta[meta['traj_uid'] == 'failed'].sum()), 0., places=5)

    def test_pair_uses_only_confirmed_actions(self):
        batch, old, metrics, _ = self.experiment('pair')
        self.assertEqual(metrics['replay/confirmed_pairs'], 1)
        self.assertLessEqual(metrics['replay/llm_calls'], metrics['replay/reserved_calls'])
        self.assertLessEqual(metrics['replay/reserved_calls'], 512)
        meta, adv = batch.non_tensor_batch, batch.batch['advantages']
        for i, op in enumerate(meta['replay_op']):
            if op not in ('set', 'add'):
                torch.testing.assert_close(adv[i], old[i])
                continue
            a, b = meta['replay_from'][i], meta['replay_to'][i]
            act = RIGHT if op == 'set' else WRONG
            self.assertEqual(meta['env_action'][i], act)
            self.assertIn(act, self.tok.decode(batch.batch['responses'][i, a:b]))
            self.assertNotIn('reason', self.tok.decode(batch.batch['responses'][i, a:b]))
            self.assertNotIn('extra', self.tok.decode(batch.batch['responses'][i, a:b]))
            want = torch.zeros_like(adv[i])
            want[a:b] = 1. if op == 'set' else -1.
            torch.testing.assert_close(adv[i], want)

    def test_abstention(self):
        for budget, confirmed in [(0, True), (512, False)]:
            batch, old, metrics, _ = self.experiment('pair', budget, confirmed)
            self.assertEqual(metrics['replay/confirmed_pairs'], 0)
            self.assertLessEqual(metrics['replay/llm_calls'], budget)
            torch.testing.assert_close(batch.batch['advantages'], old)
        batch, old, _, _ = self.experiment('redistribute', confirm_wins=False)
        original = ~batch.non_tensor_batch['replay_row'].astype(bool)
        torch.testing.assert_close(batch.batch['advantages'][original], old[original])


if __name__ == '__main__':
    unittest.main()
