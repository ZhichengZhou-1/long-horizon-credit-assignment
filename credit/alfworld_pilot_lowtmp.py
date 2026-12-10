"""Run alfworld_pilot.py unchanged, but with pool workers recycled every 2 tasks.

fast_downward copies its 35 MB libdownward.so to $TMPDIR for every game it loads and the deleted copy stays mapped
until the process exits. With 32 workers recycled every 12 tasks (two loads each) this can fill a node's 49 GB /tmp.
Same arguments as alfworld_pilot.py.
"""
import multiprocessing
import os
import runpy

_pool = multiprocessing.Pool
multiprocessing.Pool = lambda processes=None, *a, maxtasksperchild=None, **k: _pool(processes, *a, maxtasksperchild=2, **k)
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'alfworld_pilot.py'), run_name='__main__')
