"""Merge a verl FSDP actor checkpoint (model_world_size_N_rank_R.pt) into a Hugging Face folder.

Same logic as verl's scripts/model_merger.py (concatenate the DTensor shards along their shard dim,
cast to bf16), but it only needs torch + safetensors, so it runs with the vLLM env on a login node.
The config is written with torch_dtype=bfloat16: verl saves float32, and vLLM's --dtype auto would
then serve the model in float16.

Checks: every key has the same placements on all ranks; Replicate tensors are equal across ranks;
the merged shapes match an empty model built from the config (meta device).

Usage: python merge_fsdp_to_hf.py CKPT/actor OUT_DIR
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

TOKENIZER_FILES = ('added_tokens.json', 'merges.txt', 'special_tokens_map.json', 'tokenizer.json',
                   'tokenizer_config.json', 'vocab.json', 'generation_config.json')


def main(src, dst):
    shards = sorted(f for f in os.listdir(src) if f.startswith('model_world_size_'))
    world = int(shards[0].split('_')[3])
    assert len(shards) == world, shards
    sds = [torch.load(os.path.join(src, f'model_world_size_{world}_rank_{r}.pt'), map_location='cpu',
                      weights_only=False) for r in range(world)]
    merged, kinds = {}, {}
    for key in sds[0]:
        parts = [sd[key] for sd in sds]
        if hasattr(parts[0], 'placements'):
            pl = [tuple(str(p) for p in t.placements) for t in parts]
            assert all(p == pl[0] for p in pl), (key, pl)
            assert len(parts[0].placements) == 1, (key, pl[0])
            p = parts[0].placements[0]
            local = [t._local_tensor for t in parts]
            if p.is_shard():
                t = torch.cat(local, dim=p.dim)
                kinds[key] = f'shard({p.dim})'
            else:
                assert all(torch.equal(local[0], x) for x in local[1:]), key
                t = local[0]
                kinds[key] = 'replicate'
        else:
            assert all(torch.equal(parts[0], x) for x in parts[1:]), key
            t = parts[0]
            kinds[key] = 'tensor'
        merged[key] = t.to(torch.bfloat16).contiguous()

    config = json.load(open(os.path.join(src, 'config.json')))
    config['torch_dtype'] = 'bfloat16'
    # shape check against the architecture in the config
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(**config)
    cls = AutoModelForCausalLM._model_mapping[type(cfg)]  # import the module outside the meta context
    with torch.device('meta'):
        ref = cls(cfg)
    ref_sd = ref.state_dict()
    if config.get('tie_word_embeddings') and 'lm_head.weight' in merged:
        assert torch.equal(merged['lm_head.weight'], merged['model.embed_tokens.weight'])
        del merged['lm_head.weight']
    missing = [k for k in ref_sd if k not in merged and not (k == 'lm_head.weight' and config.get('tie_word_embeddings'))]
    extra = [k for k in merged if k not in ref_sd]
    bad = [k for k in merged if k in ref_sd and tuple(merged[k].shape) != tuple(ref_sd[k].shape)]
    assert not missing and not extra and not bad, (missing[:5], extra[:5], bad[:5])

    os.makedirs(dst, exist_ok=True)
    save_file(merged, os.path.join(dst, 'model.safetensors'), metadata={'format': 'pt'})
    json.dump(config, open(os.path.join(dst, 'config.json'), 'w'), indent=2)
    for f in TOKENIZER_FILES:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), dst)
    n = sum(t.numel() for t in merged.values())
    print(f'world {world}, {len(merged)} tensors ({sorted(set(kinds.values()))}), {n / 1e9:.3f}B params -> {dst}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
