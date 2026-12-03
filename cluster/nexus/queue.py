"""A work queue on a shared file system for GPU worker jobs that can be preempted (nexus scavenger).

A queue is a directory:
  tasks/<name>.sh   one task: a bash script that can be rerun and resumes from its partial outputs
  locks/<name>/     mkdir lock (atomic on NFS); file `owner` = "<jobid>.<worker> <host> <unix time>"
  done/<name>       written when the task script exits 0
  fail/<name>       one line per failed attempt; the task is skipped after MAX_FAIL failures
  logs/             task logs (written by worker.sbatch)
Tasks are claimed in sorted name order. A lock whose owner job is not running any more (preempted
and requeued, timed out, cancelled) is stale: the next worker takes it over and the task resumes.

Usage (python3 >= 3.6, stdlib only):
  queue.py claim QUEUE OWNER         print the claimed task name (nothing if no task is left)
  queue.py done|fail QUEUE NAME OWNER
  queue.py release QUEUE JOBID       drop every lock held by this job (a requeued job calls it at start)
  queue.py status QUEUE
  queue.py pending QUEUE             number of tasks not done and not failed for good (running included)
  queue.py failed QUEUE              names of the tasks that failed MAX_FAIL times
"""
import os
import subprocess
import sys
import time

MAX_FAIL = 3
LIVE = ('RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'STOPPED', 'RESIZING', 'SIGNALING')


def job_state(jobid):
    """Slurm state of a job, '' if Slurm no longer knows it, None if squeue itself failed."""
    try:
        r = subprocess.run(['squeue', '-h', '-j', jobid, '-o', '%T'], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
    except Exception:
        return None
    if r.returncode != 0:
        return '' if 'Invalid job id' in r.stderr else None
    return r.stdout.strip().split('\n')[0]


def holder(lock):
    try:
        return open(os.path.join(lock, 'owner')).read().split()[0]
    except (OSError, IndexError):
        return None


def tasks(q):
    return sorted(f[:-3] for f in os.listdir(os.path.join(q, 'tasks')) if f.endswith('.sh'))


def n_fail(q, name):
    try:
        return sum(1 for _ in open(os.path.join(q, 'fail', name)))
    except OSError:
        return 0


def claim(q, owner):
    jobid = owner.split('.')[0]
    for name in tasks(q):
        if os.path.exists(os.path.join(q, 'done', name)) or n_fail(q, name) >= MAX_FAIL:
            continue
        lock = os.path.join(q, 'locks', name)
        try:
            os.mkdir(lock)
        except FileExistsError:
            h = holder(lock)
            if h is None:  # owner file not written yet: only stale if the lock is old
                try:
                    if time.time() - os.stat(lock).st_mtime < 600:
                        continue
                except OSError:
                    continue
            else:
                hjob = h.split('.')[0]
                if hjob == jobid:  # another worker loop of this job
                    continue
                state = job_state(hjob)
                if state is None or state in LIVE:
                    continue
            try:  # take the stale lock over; the rename succeeds for one worker only
                os.rename(lock, '%s.stale.%s.%d' % (lock, owner, time.time()))
                os.mkdir(lock)
            except OSError:
                continue
        with open(os.path.join(lock, 'owner'), 'w') as f:
            f.write('%s %s %d\n' % (owner, os.uname()[1], time.time()))
        if os.path.exists(os.path.join(q, 'done', name)):  # finished while we were looking
            release_lock(lock, owner)
            continue
        print(name)
        return
    return


def release_lock(lock, owner_prefix):
    h = holder(lock)
    if h is not None and (h == owner_prefix or h.split('.')[0] == owner_prefix):
        try:
            os.remove(os.path.join(lock, 'owner'))
            os.rmdir(lock)
        except OSError:
            pass


def finish(q, name, owner, ok):
    if ok:
        open(os.path.join(q, 'done', name), 'w').write('%s %d\n' % (owner, time.time()))
    else:
        with open(os.path.join(q, 'fail', name), 'a') as f:
            f.write('%s %d\n' % (owner, time.time()))
    release_lock(os.path.join(q, 'locks', name), owner)


def release(q, jobid):
    for name in os.listdir(os.path.join(q, 'locks')):
        if '.stale.' not in name:
            release_lock(os.path.join(q, 'locks', name), jobid)


def pending(q):
    """Tasks not done and not failed for good (running ones included)."""
    return sum(1 for n in tasks(q) if not os.path.exists(os.path.join(q, 'done', n)) and n_fail(q, n) < MAX_FAIL)


def failed(q):
    return [n for n in tasks(q) if not os.path.exists(os.path.join(q, 'done', n)) and n_fail(q, n) >= MAX_FAIL]


def status(q):
    names = tasks(q)
    done = [n for n in names if os.path.exists(os.path.join(q, 'done', n))]
    failed = [n for n in names if n not in done and n_fail(q, n) >= MAX_FAIL]
    running = []
    for n in names:
        lock = os.path.join(q, 'locks', n)
        if n not in done and os.path.isdir(lock):
            h = holder(lock) or '?'
            running.append('%s:%s(%s)' % (n, h, job_state(h.split('.')[0]) or 'gone'))
    print('tasks %d  done %d  running %d  failed %d  waiting %d' % (
        len(names), len(done), len(running), len(failed), len(names) - len(done) - len(running) - len(failed)))
    for r in running:
        print('  ' + r)
    if failed:
        print('  failed: ' + ' '.join(failed))


if __name__ == '__main__':
    cmd, q = sys.argv[1], sys.argv[2]
    for d in ('tasks', 'locks', 'done', 'fail', 'logs'):
        os.makedirs(os.path.join(q, d), exist_ok=True)
    if cmd == 'claim':
        claim(q, sys.argv[3])
    elif cmd in ('done', 'fail'):
        finish(q, sys.argv[3], sys.argv[4], cmd == 'done')
    elif cmd == 'release':
        release(q, sys.argv[3])
    elif cmd == 'status':
        status(q)
    elif cmd == 'pending':
        print(pending(q))
    elif cmd == 'failed':
        print(' '.join(failed(q)))
    else:
        sys.exit(__doc__)
