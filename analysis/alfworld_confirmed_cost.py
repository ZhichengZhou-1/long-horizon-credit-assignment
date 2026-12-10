"""Audit labels, all stopping decisions and model-call costs for the four paired rescans."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def check_screen(data, orig, t):
    assert data["orig"] == orig and data["t"] == t
    draws = data["draws"]
    assert data["calls"] == sum(d["calls"] for d in draws)
    assert len({(d["action"], d["rep"]) for d in draws}) == len(draws)
    confirmable = {}
    for action in data["q"]:
        samples = [d for d in draws if d["action"] == action]
        assert samples and data["q"][action] == sum(d["won"] for d in samples)/len(samples)
        if action != orig and len(samples) == 4:
            confirmable[action] = data["q"][action]
    assert data["flip"] == (data["q"][orig] <= 0.25 and max(confirmable.values(), default=0) >= 0.75)
    return len(draws), data["calls"]


def audit(root):
    old = root/"position_probe/adaptive"
    new = root/"position_probe/confirmed8"
    ref = root/"position_probe/reference"
    rows = []
    for item in load(old/"branch_manifest.json")["sample"]:
        key = item["key"]
        source = load(root/"episodes"/f"{key}.json")
        label = load(new/key/"label.json")
        base_label = load(old/key/"label.json")
        assert base_label["game"] == source["game"] and not source["won"]
        orig_n = extra_n = gate_n = orig_calls = extra_calls = gate_calls = 0
        decisions = []
        final = None
        for t, step in enumerate(source["steps"]):
            path = f"step-{t:02}.json"
            if (old/key/path).exists():
                data = load(old/key/path)
                n, calls = check_screen(data, step["action"], t)
                orig_n += n
                orig_calls += calls
            else:
                data = load(new/key/f"screen-{t:02}.json")
                n, calls = check_screen(data, step["action"], t)
                extra_n += n
                extra_calls += calls
            if not data["flip"]:
                continue
            draws = load(new/key/f"confirm-{t:02}.json")
            wins = losses = 0
            assert 3 <= len(draws) <= 8
            for i, d in enumerate(draws):
                assert wins < 3 and losses < 6 and d["rep"] == i
                assert d["t"] == t and d["action"] == step["action"]
                wins += d["won"]
                losses += not d["won"]
            assert wins == 3 or losses == 6
            gate_n += len(draws)
            gate_calls += sum(d["calls"] for d in draws)
            decisions.append(dict(position=t+1,wins=wins,n=len(draws),accepted=losses==6))
            if losses == 6:
                final = t+1
                break
        assert orig_calls == base_label["calls"] == label["original_calls"]
        assert gate_calls == label["confirm_calls"] and extra_calls == label["extra_screen_calls"]
        assert label["decisions"] == decisions and label["position"] == final
        assert label["added_calls"] == gate_calls+extra_calls and label["total_calls"] == orig_calls+extra_calls+gate_calls
        rows.append(dict(key=key, original_position=base_label["position"], confirmed_position=final,
                         reference_position=load(ref/key/"label.json")["position"],
                         original_calls=orig_calls, extra_screen_calls=extra_calls, confirmation_calls=gate_calls,
                         original_draws=orig_n, extra_screen_draws=extra_n, confirmation_draws=gate_n,
                         added_calls=extra_calls+gate_calls, total_calls=orig_calls+extra_calls+gate_calls,
                         decisions=decisions))
    fields = ("original_calls","extra_screen_calls","confirmation_calls","added_calls","total_calls",
              "original_draws","extra_screen_draws","confirmation_draws")
    totals = {k:sum(r[k] for r in rows) for k in fields}
    return dict(trials=rows, totals=totals, call_increase_percent=100*totals["added_calls"]/totals["original_calls"],
                exact_hits=sum(r["confirmed_position"] == r["reference_position"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    print(json.dumps(audit(p.parse_args().source), indent=2))
