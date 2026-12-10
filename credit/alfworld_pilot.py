"""Run official-policy episodes and measure sampled intervention costs on ALFWorld."""
import argparse
from functools import partial
from multiprocessing import Pool
import json
from pathlib import Path
import random
from statistics import mean, median
import time

from alfworld_env import Episode, games, project, restore
from policy_client import call_llm, stable_seed


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
    temp.replace(path)


def act(ep, args, seed):
    out = call_llm(args, ep.prompt(), seed)
    if out["error"]:
        raise RuntimeError(out["error"])
    actions, valid = project([out["text"]], [ep.actions])
    return dict(action=actions[0], valid=bool(valid[0]), response=out["text"], seed=seed,
                finish=out["finish"], prompt_tokens=out["prompt_tokens"],
                completion_tokens=out["completion_tokens"])


def rollout(args, game, idx, k):
    path = args.out / "episodes" / f"{idx:03}-{k}.json"
    if path.exists():
        return json.loads(path.read_text())
    ep = Episode(game)
    row = dict(game=game, idx=idx, k=k, initial=ep.snapshot(), steps=[])
    start = time.monotonic()
    try:
        while not ep.done:
            step = act(ep, args, stable_seed(args.seed, idx, k, len(ep.history)))
            step["after"] = ep.step(step["action"])
            row["steps"].append(step)
        row.update(won=bool(ep.state.won), seconds=time.monotonic()-start)
    finally:
        ep.close()
    restore(row, len(row["steps"])).close()
    save(path, row)
    print(f"verified {idx:03}-{k} win={row['won']} turns={len(row['steps'])}", flush=True)
    return row


def continuation(args, row, t, action, rep, phase):
    ep = restore(row, t)
    try:
        ep.step(action)
        calls = 0
        while not ep.done:
            seed = stable_seed(args.seed, phase, row["idx"], row["k"], t, action, rep, calls)
            step = act(ep, args, seed)
            ep.step(step["action"])
            calls += 1
        return dict(t=t, action=action, rep=rep, calls=calls, won=bool(ep.state.won))
    finally:
        ep.close()


def cost_probe(args, row, t, action):
    return dict(idx=row["idx"], k=row["k"],
                **continuation(args, row, t, action, 0, "cost-probe"))


def describe(xs):
    if not xs:
        return dict(n=0)
    return dict(n=len(xs), mean=mean(xs), median=median(xs), max=max(xs))


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "episodes").mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    # One trial per physical task specification, so alternate annotations cannot duplicate a task.
    scenarios = {}
    for game in games():
        scenarios.setdefault(Path(game).parent.parent.name, []).append(game)
    selected = [rng.choice(scenarios[s]) for s in rng.sample(sorted(scenarios), args.games)]
    manifest = dict(model=args.model, revision=args.revision, temperature=args.temperature,
                    seed=args.seed, tasks=selected, repeats=args.repeats, max_tokens=args.max_tokens,
                    split="valid_seen", horizon=50)
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing run manifest differs from the requested experiment")
    save(path, manifest)
    keys = [(game, idx, k) for idx, game in enumerate(selected) for k in range(args.repeats)]
    pending = [x for x in keys if not (args.out / "episodes" / f"{x[1]:03}-{x[2]}.json").exists()]
    start = time.monotonic()
    with Pool(args.workers, maxtasksperchild=12) as pool:
        # Workers only share the local inference server. Each trajectory gets its own TextWorld engine.
        rows = pool.starmap(partial(rollout, args), keys, chunksize=1)
        elapsed = time.monotonic()-start
        failures = [r for r in rows if not r["won"]]
        active = {(i,k) for _,i,k in pending}
        steps = sum(len(r["steps"]) for r in rows if (r["idx"],r["k"]) in active)
        summary = dict(n=len(rows), wins=len(rows)-len(failures),
                       success_rate=(len(rows)-len(failures))/len(rows),
                       failure_length=describe([len(r["steps"]) for r in failures]),
                       admissible_per_step=describe([sum(a != "help" for a in s["actions"])
                           for r in rows for s in [r["initial"]]+[v["after"] for v in r["steps"][:-1]]]),
                       timed_episodes=len(pending), timed_seconds=elapsed,
                       calls_per_second=steps/elapsed if steps else None)
        save(args.out / "pilot_summary.json", summary)
        # Spread the throughput probe across early, middle and late positions of four failed games.
        by_game = {}
        for r in failures:
            by_game.setdefault(r["idx"], r)
        probes = []
        for row in rng.sample(list(by_game.values()), min(4, len(by_game))):
            for t in sorted({0, len(row["steps"])//2, len(row["steps"])-1}):
                state = row["initial"] if t == 0 else row["steps"][t-1]["after"]
                orig = row["steps"][t]["action"]
                alts = [a for a in state["actions"] if a not in (orig,"help")]
                if alts:
                    probes.append((row, t, rng.choice(alts)))
        probe_start = time.monotonic()
        results = pool.starmap(partial(cost_probe, args), probes, chunksize=1)
        save(args.out / "continuation_probe.json", results)
        summary.update(probe_seconds=time.monotonic()-probe_start,
                       probe_continuation_calls=describe([r["calls"] for r in results]))
        save(args.out / "pilot_summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--workers", type=int, default=16)
    main(p.parse_args())
