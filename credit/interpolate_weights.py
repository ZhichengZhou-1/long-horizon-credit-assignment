"""Linear weight interpolation between a base model and a model fine-tuned from it (a stand-in for a
mid-training checkpoint when none was saved): w = (1 - alpha) * base + alpha * tuned, per tensor, in float32,
stored in the tuned model's dtype and shard layout. Config, tokenizer and generation files come from the tuned
model. Both models must have the same tensor names and shapes.

Usage: python3 interpolate_weights.py BASE_DIR TUNED_DIR OUT_DIR ALPHA
"""
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def index(d):
    return json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']


def main(base, tuned, out, alpha):
    alpha = float(alpha)
    wb, wt = index(base), index(tuned)
    if set(wb) != set(wt):
        raise ValueError('tensor names differ: %s' % sorted(set(wb) ^ set(wt))[:10])
    tmp = out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for f in sorted(os.listdir(tuned)):
        if not f.endswith('.safetensors') and os.path.isfile(os.path.join(tuned, f)):
            shutil.copy(os.path.join(tuned, f), tmp)
    handles = {}

    def base_tensor(name):
        f = wb[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(base, f), 'pt')
        return handles[f].get_tensor(name)

    n = 0
    for shard in sorted(set(wt.values())):
        tensors = {}
        with safe_open(os.path.join(tuned, shard), 'pt') as h:
            for name in h.keys():
                t, b = h.get_tensor(name), base_tensor(name)
                if t.shape != b.shape:
                    raise ValueError('%s: shape %s vs %s' % (name, tuple(b.shape), tuple(t.shape)))
                tensors[name] = ((1 - alpha) * b.float() + alpha * t.float()).to(t.dtype).contiguous()
                n += 1
        save_file(tensors, os.path.join(tmp, shard), metadata={'format': 'pt'})
        print('wrote %s (%d tensors)' % (shard, len(tensors)), flush=True)
    if n != len(wt):
        raise ValueError('wrote %d of %d tensors' % (n, len(wt)))
    json.dump(dict(base=os.path.abspath(base), tuned=os.path.abspath(tuned), alpha=alpha, tensors=n),
              open(os.path.join(tmp, 'interpolation.json'), 'w'), indent=1)
    os.replace(tmp, out)


if __name__ == '__main__':
    main(*sys.argv[1:5])
