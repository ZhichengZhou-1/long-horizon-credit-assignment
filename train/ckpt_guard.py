"""Check a run's checkpoint before resuming it (the lab VM is a spot instance and can be evicted at any time).

latest_checkpointed_iteration.txt must name a checkpoint whose files are all intact. verl's .pt files are zip archives,
so a file cut short by an eviction has no central directory, and a hole of zeros fails the CRC check. If the named step
is broken, the tracker is pointed at the newest intact global_step_N; if none is intact, the tracker is moved aside and
train_session.sh starts the run from FORK again.

Usage: python3 ckpt_guard.py CKPT_DIR [--dry-run]     (system python 3, stdlib only)
"""
import glob
import os
import re
import sys
import time
import zipfile


def intact(step_dir):
    """(ok, reason) for one global_step_N directory: actor model + optim shards and data.pt, every member's CRC checked."""
    pts = sorted(glob.glob(os.path.join(step_dir, 'actor', '*.pt')))
    names = [os.path.basename(p) for p in pts]
    if not any(n.startswith('model_world_size') for n in names) or not any(n.startswith('optim_world_size') for n in names):
        return False, 'no model / optim shards'
    for p in pts + [os.path.join(step_dir, 'data.pt')]:
        if not os.path.exists(p):
            return False, f'{os.path.basename(p)} missing'
        try:
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
        except Exception as e:  # truncated: BadZipFile; unreadable: OSError
            return False, f'{os.path.basename(p)}: {type(e).__name__}: {e}'
        if bad is not None:
            return False, f'{os.path.basename(p)}: CRC error in {bad}'
    return True, f'intact ({len(pts)} shards + data.pt)'


def main():
    ck = sys.argv[1]
    dry = '--dry-run' in sys.argv
    tracker = os.path.join(ck, 'latest_checkpointed_iteration.txt')
    if not os.path.exists(tracker):
        print(f'ckpt_guard: no {tracker}, nothing to check')
        return
    named = int(open(tracker).read().strip())
    steps = sorted((int(m.group(1)) for d in os.listdir(ck) for m in [re.fullmatch(r'global_step_(\d+)', d)] if m),
                   reverse=True)
    t0 = time.time()
    for s in [named] + [s for s in steps if s < named]:
        ok, why = intact(os.path.join(ck, f'global_step_{s}'))
        print(f'ckpt_guard: global_step_{s}: {why} ({time.time() - t0:.0f} s)')
        if ok:
            if s != named:
                print(f'ckpt_guard: tracker said {named}, resuming from {s} instead' + (' (dry run)' if dry else ''))
                if not dry:
                    with open(tracker + '.tmp', 'w') as f:
                        f.write(str(s))
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tracker + '.tmp', tracker)
            return
    print('ckpt_guard: no intact checkpoint; tracker moved aside, the run starts from FORK' + (' (dry run)' if dry else ''))
    if not dry:
        os.replace(tracker, tracker + f'.broken_{int(time.time())}')


if __name__ == '__main__':
    main()
