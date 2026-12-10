"""Rescan one failed trajectory, using fresh original-action draws to confirm adaptive flips."""
import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from alfworld_first_flip import run_step
from alfworld_pilot import continuation, save

PHASE = "adaptive-original-confirm8-v1"


def load(path):
    return json.loads(path.read_text())


def confirm(pool, args, row, t, checkpoint):
    """Batch only samples guaranteed to be needed before either stopping boundary."""
    draws = load(checkpoint) if checkpoint.exists() else []
    action = row["steps"][t]["action"]
    while True:
        wins = sum(d["won"] for d in draws)
        losses = len(draws) - wins
        if wins == 3 or losses == 6:
            return draws, losses == 6
        batch = min(3 - wins, 6 - losses)
        work = [(row, t, action, i, PHASE) for i in range(len(draws), len(draws) + batch)]
        draws.extend(pool.starmap(partial(continuation, args), work, chunksize=1))
        save(checkpoint, draws)


def main(args):
    root = args.source
    old = root/"position_probe"/"adaptive"
    manifest = load(old/"branch_manifest.json")
    run = load(root/"manifest.json")
    key = manifest["sample"][args.sample_index]["key"]
    row = load(root/"episodes"/f"{key}.json")
    if manifest["parent"] != run or row["won"] or row["game"] != run["tasks"][row["idx"]]:
        raise ValueError("Source episode or policy mismatch")
    for name in ("model", "temperature", "max_tokens", "seed"):
        setattr(args, name, run[name])
    args.mode = "adaptive"  # Identical screening seeds and sampling rule to the original run.
    dest = args.out/key
    dest.mkdir(parents=True, exist_ok=True)
    spec = dict(source=manifest, key=key, confirmation_phase=PHASE)
    if (dest/"manifest.json").exists():
        if load(dest/"manifest.json") != spec:
            raise ValueError("Run manifest changed")
    else:
        save(dest/"manifest.json", spec)
    if (dest/"label.json").exists():
        return
    baseline = load(old/key/"label.json")
    reused = extra_screen = confirm_calls = confirm_draws = 0
    position = None
    decisions = []
    with Pool(args.workers, maxtasksperchild=20) as pool:
        for t in range(len(row["steps"])):
            path = old/key/f"step-{t:02}.json"
            if path.exists():
                screen = load(path)
                reused += screen["calls"]
            else:
                path = dest/f"screen-{t:02}.json"
                if not path.exists():
                    save(path, run_step(pool, args, row, t))
                screen = load(path)
                extra_screen += screen["calls"]
            if screen["t"] != t or screen["orig"] != row["steps"][t]["action"]:
                raise ValueError("Screen and logged action differ")
            if screen["flip"]:
                draws, accepted = confirm(pool, args, row, t, dest/f"confirm-{t:02}.json")
                confirm_calls += sum(d["calls"] for d in draws)
                confirm_draws += len(draws)
                decisions.append(dict(position=t+1, wins=sum(d["won"] for d in draws),
                                      n=len(draws), accepted=accepted))
                print(key, decisions[-1], flush=True)
                if accepted:
                    position = t+1
            save(dest/"progress.json", dict(tested=t+1, decisions=decisions,
                extra_screen=extra_screen, confirm_calls=confirm_calls))
            if position is not None:
                break
    if reused != baseline["calls"]:
        raise ValueError("Accounting differs from original adaptive run")
    save(dest/"label.json",dict(key=key, position=position, tested_steps=t+1, decisions=decisions,
         original_position=baseline["position"], original_calls=reused, extra_screen_calls=extra_screen,
         confirm_draws=confirm_draws, confirm_calls=confirm_calls, added_calls=extra_screen+confirm_calls,
         total_calls=reused+extra_screen+confirm_calls, ended_at=time.time()))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base-url",required=True)
    p.add_argument("--sample-index",type=int,required=True)
    p.add_argument("--workers",type=int,default=16)
    main(p.parse_args())
