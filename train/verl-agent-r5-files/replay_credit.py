"""Evidence and token-level credit for the WebShop replay ablations."""
from collections import defaultdict
import re

import torch


def action_span(tokenizer, response, action):
    """Return a half-open span of whole action tokens. Never include reasoning or padding."""
    ids = response.tolist()
    def prefix(n):
        return tokenizer.decode(ids[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    text = prefix(len(ids))
    match = re.search(r'<action>(.*?)</action>', text, re.I | re.S)
    if not match or match[1].strip().lower() != action.lower():
        return None
    # Token boundaries may straddle a tag. Drop that boundary token if it
    # also contains outside text. Require that the entire payload is retained.
    def first_boundary_at_least(offset):
        lo, hi = 0, len(ids) + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if len(prefix(mid)) < offset:
                lo = mid + 1
            else:
                hi = mid
        return lo

    start = first_boundary_at_least(match.start())
    end = first_boundary_at_least(match.end() + 1) - 1
    left, right = prefix(start), prefix(end)
    if (not text.startswith(left) or not text.startswith(right)
            or len(left) > match.start(1) or len(right) < match.end(1) or start >= end):
        return None
    return start, end


def screening_winner(outcomes, orig, alternatives):
    """Choose once, before seeing the independently restored confirmation branches."""
    tried = [act for act in alternatives if act != orig and outcomes.get(act)]
    def rate(action):
        samples = outcomes[action]
        return sum(win for win, _ in samples) / len(samples)
    best = max(tried, key=rate, default=None)
    return best if best is not None and rate(best) > 0 else None


def credit_role(orig_outcomes, confirmation, min_orig=4, min_alt=3):
    """Use only fresh original rollouts and held-out trials of a prespecified alternative."""
    if len(orig_outcomes) < min_orig:
        return 'keep'
    orig = sum(w for w, _ in orig_outcomes) / len(orig_outcomes)
    if orig > 0.75:  # even a perfect alternative improves by less than 0.25
        return 'donor'
    if orig <= 0.25 and len(confirmation) >= min_alt:
        if sum(confirmation) / len(confirmation) >= 0.75:
            return 'recipient'
    return 'keep'


def redistribute_penalty(advantages, mask, metadata):
    """Transfer negative GRPO action-token mass only within the original trajectory.

    At most erase a donor's original penalty or double a recipient's. Capped
    transfers leave surplus at the donors. Actual PPO gradients need not sum to zero.
    """
    groups = defaultdict(lambda: {'donor': [], 'recipient': []})
    for i, role in enumerate(metadata['replay_op']):
        if role in ('donor', 'recipient') and not metadata['replay_row'][i]:
            start, end = int(metadata['replay_from'][i]), int(metadata['replay_to'][i])
            values = advantages[i, start:end]
            penalty = (-values).clamp_min(0) * mask[i, start:end]
            if penalty.sum() > 0:
                groups[metadata['traj_uid'][i]][role].append((values, penalty))

    moved, trajectories = 0.0, 0
    for roles in groups.values():
        donors, recipients = roles['donor'], roles['recipient']
        if not donors or not recipients:
            continue
        supply = sum(float(p.sum()) for _, p in donors)
        capacity = sum(float(p.sum()) for _, p in recipients)
        transfer = min(supply, capacity)
        for values, penalty in donors:
            values.add_(penalty, alpha=transfer / supply)
        for values, penalty in recipients:
            values.add_(penalty, alpha=-transfer / capacity)
        moved += transfer
        trajectories += 1
    return moved, trajectories
