"""CPU-only validation of expert, random and logged policy trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "credit"))
from alfworld_env import Episode, games, restore


def verify(row):
    ep = restore(row, len(row["steps"]))
    ep.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--policy-dir", type=Path)
    args = parser.parse_args()
    rng = random.Random(42)
    tasks = rng.sample(games(), args.games)
    counts = Counter()
    for game in tasks:
        for name in ("expert", "random"):
            ep = Episode(game, expert=name == "expert")
            try:
                row = dict(game=game, initial=ep.snapshot(), steps=[])
                while not ep.done:
                    action = (ep.state["extra.expert_plan"][0] if name == "expert"
                              else rng.choice(ep.actions))
                    row["steps"].append(dict(action=action, after=ep.step(action)))
            finally:
                ep.close()
            verify(row)
            counts[name + "_episodes"] += 1
            counts[name + "_steps"] += len(row["steps"])
            counts[name + "_wins"] += row["steps"][-1]["after"]["won"]
    if args.policy_dir:
        files = sorted(args.policy_dir.glob("*.json"))
        if not files:
            raise ValueError("No logged policy episodes found")
        for path in files:
            row = json.loads(path.read_text())
            verify(row)
            counts["policy_episodes"] += 1
            counts["policy_steps"] += len(row["steps"])
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
