"""Exact 8+8 split-half label audit, conditional on archived 16-draw ALFWorld banks."""
import json
from fractions import Fraction
from math import comb, prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/alfworld_A_pilot"


def pair_distribution(bits, qualifies):
    """Flags in two complementary halves of a uniformly random split."""
    wins = bits.count("1")
    assert len(bits) == 16 and set(bits) <= {"0", "1"}
    pair = {(a,b): Fraction(0) for a in (False, True) for b in (False, True)}
    for j in range(max(0, wins-8), min(8, wins)+1):
        ways = comb(wins, j) * comb(16-wins, 8-j)
        pair[qualifies(j), qualifies(wins-j)] += Fraction(ways, comb(16, 8))
    assert sum(pair.values()) == 1
    return pair


def half_labels(step):
    banks = step["wins"]
    orig = step["original"]
    orig_pair = pair_distribution(banks[orig], lambda j: j <= 2)
    alternatives = [pair_distribution(bits, lambda j: j >= 6)
                    for action,bits in banks.items() if action != orig]
    if len(alternatives) != step["alternatives"]:
        assert not alternatives and banks[orig].count("1") > 4
        return None, orig_pair
    # Split independently for each action. The two halves within each action are complementary.
    no_alt_a = prod(p[False,False]+p[False,True] for p in alternatives)
    no_alt_b = prod(p[False,False]+p[True,False] for p in alternatives)
    no_alt_either = prod(p[False,False] for p in alternatives)
    both = orig_pair[True,True] * (1-no_alt_a-no_alt_b+no_alt_either)
    one_half = (orig_pair[True,True]+orig_pair[True,False]) * (1-no_alt_a)
    exactly_one = 2*(one_half-both)
    return dict(both_positive=both, exactly_one_positive=exactly_one,
                neither_positive=1-both-exactly_one, marginal_positive=one_half), orig_pair


def summarize(row):
    prior_both_definitely_negative = Fraction(1)
    earlier_with_missing_alts = []
    earlier_potential = []
    split_rows = []
    for step in row["steps"]:
        pos = step["position"]
        pair, orig = half_labels(step)
        split_rows.append(dict(position=pos, logged_actions=len(step["wins"]),
                               p_both_original_pass=orig[True,True], step_label=pair))
        if pos == row["reference_position"]:
            assert pair is not None and pos == len(row["steps"])
            banks = step["wins"]
            orig_key = step["original"]
            best = max(v.count("1") for a,v in banks.items() if a!=orig_key)
            return dict(reference_position=pos, original_wins=banks[orig_key].count("1"),
                        best_alternative_wins=best, at_reference=pair,
                        earlier_missing_alternative_banks=earlier_with_missing_alts,
                        earlier_potentially_positive_but_unverified=earlier_potential,
                        both_certifiably_same_reference_earliest=prior_both_definitely_negative*pair["both_positive"],
                        both_same_reference_earliest_upper_bound=pair["both_positive"],
                        by_step=split_rows)
        if pair is None:
            earlier_with_missing_alts.append(pos)
            if orig[False,False] < 1:
                earlier_potential.append(pos)
            prior_both_definitely_negative *= orig[False,False]
        else:
            prior_both_definitely_negative *= pair["neither_positive"]
    raise ValueError("Expected a complete reference-positive trajectory")


if __name__ == "__main__":
    rows = json.loads((ROOT/"reference_split_inputs.json").read_text())
    result = {key:summarize(row) for key,row in rows.items()}
    (ROOT/"split_half_stability.json").write_text(json.dumps(
        dict(half_size=8, partitions_per_action=comb(16,8), split_method="uniform complementary halves, independent across actions and steps",
             source="reference_split_inputs.json", trajectories=result), indent=2, default=float)+"\n")
    for k,r in result.items():
        print(k,r["original_wins"],r["best_alternative_wins"],
              [round(float(p),6) for p in r["at_reference"].values()],
              len(r["earlier_missing_alternative_banks"]), len(r["earlier_potentially_positive_but_unverified"]),
              float(r["both_certifiably_same_reference_earliest"]))
