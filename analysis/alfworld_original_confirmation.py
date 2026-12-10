"""Offline confirmation of the four first adaptive flips with logged original-action draws."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/alfworld_A_pilot"


def reject(wins, total):
    # Equality at 25% still satisfies the original-action criterion for a flip.
    return 4 * wins > total


def candidate(row, n, pool_original):
    original = row["adaptive"] if pool_original else []
    bank = row["reference"]
    prefix = bank[:n]
    prior = sum(r["won"] for r in original)
    total = len(original) + n
    wins = sum(r["won"] for r in prefix)
    bank_wins = sum(r["won"] for r in bank)
    cutoff = total // 4
    possibilities = sum(
        math.comb(bank_wins, j) * math.comb(len(bank)-bank_wins, n-j)
        for j in range(max(0, n+bank_wins-len(bank)), min(bank_wins,n)+1)
        if reject(prior+j, total)
    )
    # Same decision as a fixed batch. Stop once neither outcome of remaining draws can change it.
    running = prior
    cost = 0
    for count, r in enumerate(prefix, 1):
        running += r["won"]
        cost += r["calls"]
        if running > cutoff or running + n-count <= cutoff:
            break
    return dict(wins=wins, rejected=reject(prior+wins, total),
                calls=sum(r["calls"] for r in prefix), decisive_draws=count, decisive_calls=cost,
                reject_fraction_over_subsets=possibilities/math.comb(len(bank), n),
                remaining_wins=bank_wins-wins, remaining_draws=len(bank)-n)


def main():
    rows = json.loads((ROOT/"original_action_draws.json").read_text())
    audit = json.loads((ROOT/"final_audit.json").read_text())
    original_run = audit["position_tests"]["adaptive"]
    base = sum(r["calls"] for r in original_run)
    sec_per_call = sum(r["elapsed_seconds"] for r in original_run)/base
    result = dict(adaptive_calls=base, adaptive_seconds_per_call=sec_per_call, budgets={})
    for n in (2, 4, 8, 12, 16):
        for name, pooled in [("fresh",False),("pooled",True)]:
            scores = {key:candidate(row, n, pooled) for key,row in rows.items()}
            false = [key for key,r in rows.items() if r["position"]!=r["reference_position"]]
            true = sorted(set(rows)-set(false))
            calls = sum(v["calls"] for v in scores.values())
            result["budgets"][f"{name}_{n}"] = dict(
                false_filtered=sum(scores[k]["rejected"] for k in false),
                true_retained=sum(not scores[k]["rejected"] for k in true),
                joint_fraction_independent_subsets=math.prod(scores[k]["reject_fraction_over_subsets"] for k in false)
                    *math.prod(1-scores[k]["reject_fraction_over_subsets"] for k in true),
                calls=calls, percent_of_adaptive=100*calls/base,
                equivalent_minutes=calls*sec_per_call/60,
                decisive_calls=sum(v["decisive_calls"] for v in scores.values()),
                decisive_draws=sum(v["decisive_draws"] for v in scores.values()), by_key=scores)
    path = ROOT/"original_action_confirmation.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    for k,v in result["budgets"].items():
        print(k,*(v[x] for x in ("false_filtered","true_retained","calls","percent_of_adaptive","equivalent_minutes","joint_fraction_independent_subsets","decisive_draws","decisive_calls")))


if __name__ == "__main__":
    main()
