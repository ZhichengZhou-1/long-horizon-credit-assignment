"""Earliest flip under adaptive replay or an independent 16-rollout reference.

A flip needs original P(win) <= .25 and some alternative P(win) >= .75.
For the reference, a high original rules out the whole step, even if an
alternative wins. All eligible actions are considered when the original is low.
Only completed steps are checkpointed. Incomplete runs never count as no-flip.
"""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from multiprocessing import Pool
from pathlib import Path
import random

from alfworld_pilot import continuation, save


def run_step(pool, args, row, t):
    state = row["initial"] if t == 0 else row["steps"][t-1]["after"]
    orig = row["steps"][t]["action"]
    alts = list(dict.fromkeys(a for a in state["actions"] if a not in (orig, "help")))
    draws = []
    def sample(actions, reps):
        work = [(row, t, a, r, args.mode) for a in actions for r in reps]
        results = pool.starmap(partial(continuation, args), work, chunksize=1)
        draws.extend(results)
        return results

    if args.mode == "adaptive":
        first = sample([orig] + alts, [0])
        hits = [x["action"] for x in first[1:] if x["won"] and not first[0]["won"]]
        if hits:
            sample([orig] + hits, range(1, 4))
    else:
        original = sample([orig], range(16))
        if sum(x["won"] for x in original) <= 4:
            sample(alts, range(16))
    outcomes = defaultdict(list)
    for d in draws:
        outcomes[d["action"]].append(d["won"])
    q = {a:sum(w)/len(w) for a,w in outcomes.items()}
    rescued = [a for a in alts if q.get(a, 0) >= .75 and q[orig] <= .25]
    return dict(t=t, orig=orig, eligible=len(alts), flip=bool(rescued), rescuing_actions=rescued,
                q=q, draws=draws, calls=sum(d["calls"] for d in draws))


def choose_rows(root, args):
    manifest = json.loads((root/"manifest.json").read_text())
    by_task = defaultdict(list)
    for path in sorted((root/"episodes").glob("*.json")):
        row = json.loads(path.read_text())
        by_task[row["idx"]].append(row)
    if len(by_task) != len(manifest["tasks"]) or any(
        sorted(r["k"] for r in by_task[i]) != list(range(manifest["repeats"]))
        for i in range(len(manifest["tasks"]))
    ):
        raise ValueError("Pilot episodes are incomplete")
    rng = random.Random(args.sample_seed)
    candidates = []
    for idx in sorted(by_task):
        failures = [r for r in by_task[idx] if not r["won"]]
        if failures:
            candidates.append(rng.choice(failures))
    if args.mode == "reference" and args.adaptive_dir:
        strata = defaultdict(list)
        for r in candidates:
            label = json.loads((args.adaptive_dir / key(r) / "label.json").read_text())
            if label["game"] != r["game"] or label["k"] != r["k"]:
                raise ValueError("Adaptive label does not match source episode")
            strata["flip" if label["position"] is not None else "noflip"].append(r)
        target = min(args.n_flip + args.n_noflip, len(candidates))
        n_flip = min(len(strata["flip"]), max(args.n_flip, target - len(strata["noflip"])))
        picked = []
        for stratum, n in [("flip", n_flip), ("noflip", target - n_flip)]:
            rows = strata[stratum]
            # Every represented stratum must have nonzero inclusion probability.
            if rows and n < 1:
                raise ValueError("Both populated strata need a positive sample")
            selected = rng.sample(rows, min(n,len(rows)))
            for r in selected:
                r["stratum"] = stratum
                r["weight"] = len(rows)/len(selected)
            picked.extend(selected)
        return picked
    rng.shuffle(candidates)
    return candidates[:args.limit]


def key(row):
    return f"{row['idx']:03}-{row['k']}"


def main(args):
    run = json.loads((args.source/"manifest.json").read_text())
    for name in ("model", "temperature", "max_tokens", "seed"):
        setattr(args, name, run[name])
    rows = choose_rows(args.source, args)
    args.out.mkdir(parents=True, exist_ok=True)
    selected = dict(parent=run, mode=args.mode, sample_seed=args.sample_seed,
                    sample=[dict(key=key(r),weight=r.get("weight",1),stratum=r.get("stratum"))
                            for r in rows])
    manifest = args.out/"branch_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != selected:
        raise ValueError("Output belongs to another sample or policy")
    save(manifest, selected)
    labels = []
    with Pool(args.workers, maxtasksperchild=20) as pool:
        for row in rows:
            dest = args.out/key(row)
            dest.mkdir(exist_ok=True)
            calls, pos = 0, None
            for t in range(len(row["steps"])):
                path = dest/f"step-{t:02}.json"
                if path.exists():
                    result = json.loads(path.read_text())
                else:
                    result = run_step(pool, args, row, t)
                    save(path,result)
                calls += result["calls"]
                if result["flip"]:
                    pos = t+1
                    break
            label = dict(game=row["game"], idx=row["idx"], k=row["k"], position=pos,
                         steps=len(row["steps"]), calls=calls, weight=row.get("weight",1))
            save(dest/"label.json",label)
            labels.append(label)
            positives = [r for r in labels if r["position"] is not None]
            denominator = sum(r["weight"] for r in positives)
            summary = dict(mode=args.mode, completed=len(labels), sample=len(rows), flips=len(positives),
                first_step_hits=sum(r["position"]==1 for r in positives),
                first_step_accuracy=(sum(r["weight"] for r in positives if r["position"]==1)/denominator
                                     if denominator else None),
                positions=dict(Counter(r["position"] for r in positives)),
                continuation_calls=sum(r["calls"] for r in labels))
            save(args.out/"position_summary.json",summary)
            print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base-url",required=True)
    p.add_argument("--mode",choices=["adaptive","reference"],required=True)
    p.add_argument("--adaptive-dir",type=Path)
    p.add_argument("--n-flip",type=int,default=25)
    p.add_argument("--n-noflip",type=int,default=10)
    p.add_argument("--limit",type=int)
    p.add_argument("--sample-seed",type=int,default=41)
    p.add_argument("--workers",type=int,default=16)
    main(p.parse_args())
