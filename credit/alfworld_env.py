"""Addressable ALFWorld TextWorld episodes with verl-agent's policy interface."""
import hashlib
import json
import os
import runpy
from pathlib import Path

import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredExpert

from config import verl_agent_dir

ENV = Path(verl_agent_dir()) / "agent_system/environments"
TEMPLATES = runpy.run_path(str(ENV / "prompts/alfworld.py"))
project = runpy.run_path(str(ENV / "env_package/alfworld/projection.py"))["alfworld_projection"]
LIMIT = 50


def data_root():
    return Path(os.environ["ALFWORLD_DATA"]) / "json_2.1.1"


def games(split="valid_seen"):
    root = data_root()
    selected = []
    for path in sorted((root / split).glob("*/*/game.tw-pddl")):
        if "movable" in str(path) or "Sliced" in str(path):
            continue
        if path.with_name("traj_data.json").is_file() and json.loads(path.read_text()).get("solvable"):
            selected.append(str(path.relative_to(root)))
    return selected


class Episode:
    def __init__(self, game, expert=False):
        wrappers = [AlfredDemangler]
        if expert:
            wrappers.append(AlfredExpert)
        self.env = textworld.start(str(data_root() / game), textworld.EnvInfos(
            won=True, admissible_commands=True, facts=expert), wrappers=wrappers)
        self.state = self.env.reset()
        _, marker, self.task = self.state.feedback.partition("Your task is to: ")
        if not marker:
            raise ValueError(f"Missing task in {game}")
        self.task = self.task.strip()
        self.history = []
        self.done = False

    @property
    def actions(self):
        return self.state.admissible_commands

    def prompt(self):
        values = dict(current_observation=self.state.feedback,
                      admissible_actions="\n ".join(f"'{a}'" for a in self.actions if a != "help"))
        if not self.history:
            return TEMPLATES["ALFWORLD_TEMPLATE_NO_HIS"].format(**values)
        n = len(self.history)
        history = "\n".join(f"[Observation {i}: '{obs}', Action {i}: '{act}']"
                            for i, (obs, act) in enumerate(self.history[-2:], max(1, n-1)))
        return TEMPLATES["ALFWORLD_TEMPLATE"].format(**values, task_description=self.task,
            step_count=n, history_length=min(2, n), action_history=history, current_step=n+1)

    def snapshot(self):
        return dict(obs=self.state.feedback, actions=list(self.actions), won=bool(self.state.won),
                    done=self.done, reward=10.0 * bool(self.state.won),
                    prompt_sha=hashlib.sha256(self.prompt().encode()).hexdigest())

    def step(self, action):
        if self.done:
            raise ValueError("Episode already finished")
        self.history.append((self.state.feedback, action))
        self.state, _, done = self.env.step(action)
        self.done = bool(done or len(self.history) >= LIMIT)
        return self.snapshot()

    def close(self):
        self.env.close()


def restore(row, prefix):
    """Rebuild and validate every state up to and including the requested offset."""
    if not 0 <= prefix <= len(row["steps"]):
        raise ValueError("Invalid prefix length")
    ep = Episode(row["game"])
    try:
        if ep.snapshot() != row["initial"]:
            raise ValueError(f"Reset mismatch: {row['game']}")
        for i, step in enumerate(row["steps"][:prefix]):
            result = ep.step(step["action"])
            if result != step["after"]:
                fields = [k for k in result if result[k] != step["after"].get(k)]
                raise ValueError(f"Replay mismatch: {row['game']} step {i+1}, {fields}")
        return ep
    except BaseException:
        ep.close()
        raise
