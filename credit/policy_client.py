"""Shared seeded chat sampler for fixed-policy evaluations."""
import hashlib
import json
import threading

import requests

_local = threading.local()


def stable_seed(*parts):
    return int(hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2 ** 31)


def call_llm(args, prompt, seed):
    if not hasattr(_local, 'session'):
        _local.session = requests.Session()
    body = {'model': args.model, 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': args.temperature, 'top_p': 1.0, 'max_tokens': args.max_tokens, 'seed': seed,
            # verl-agent rollout sampling (top_k=-1, no repetition penalty). Set explicitly: by default
            # vLLM fills unset params from the model's generation_config (Qwen2.5: top_k=20,
            # repetition_penalty=1.05), which made 7B write "[action>" and 1.5B reason in Chinese.
            'top_k': -1, 'repetition_penalty': 1.0}
    try:
        r = _local.session.post(f'{args.base_url}/chat/completions', json=body, timeout=900)
        r.raise_for_status()
        d = r.json()
        c = d['choices'][0]
        return {'text': c['message']['content'] or '', 'finish': c['finish_reason'],
                'prompt_tokens': d['usage']['prompt_tokens'],
                'completion_tokens': d['usage']['completion_tokens'], 'error': None}
    except Exception as e:  # e.g. prompt longer than max-model-len: counts as an invalid action
        return {'text': '', 'finish': 'error', 'prompt_tokens': 0, 'completion_tokens': 0,
                'error': f'{type(e).__name__}: {str(e)[:300]}'}
