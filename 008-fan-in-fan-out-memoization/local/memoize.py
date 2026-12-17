"""
Parte 2: la step memoization scritta a mano.

    fingerprint = hash(codice dello step, argomenti, versione)

@memoize          cache su filesystem (un solo computer)
@memoize_redis    cache condivisa tra processi, con lock contro lo stampede
"""

import functools
import hashlib
import inspect
import json
import os
import pickle
import tempfile
import time
import uuid

import torch


def _canonical(value):
    """Rappresentazione deterministica e serializzabile di un argomento."""
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().contiguous()
        digest = hashlib.sha256(t.numpy().tobytes()).hexdigest()
        return ["tensor", str(t.dtype), list(t.shape), digest]
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Argomento non supportato nella fingerprint: {type(value)}")


def fingerprint(func, args, kwargs, version=""):
    # Legare gli argomenti alla firma rende f(x, 32) uguale a f(x, max_len=32)
    bound = inspect.signature(func).bind(*args, **kwargs)
    bound.apply_defaults()
    payload = {
        "name": func.__name__,
        "code": inspect.getsource(func),
        "args": _canonical(dict(bound.arguments)),
        "version": version,
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def memoize(cache_dir=".step_cache", version=""):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = fingerprint(func, args, kwargs, version)
            path = os.path.join(cache_dir, f"{key}.pkl")
            if os.path.exists(path):
                print(f"  HIT  {func.__name__} {key[:10]}")
                with open(path, "rb") as f:
                    return pickle.load(f)  # solo cache di cui ci si fida
            print(f"  MISS {func.__name__} {key[:10]}")
            result = func(*args, **kwargs)
            os.makedirs(cache_dir, exist_ok=True)
            # scrittura atomica: nessuno legge mai un file a meta'
            fd, tmp = tempfile.mkstemp(dir=cache_dir)
            with os.fdopen(fd, "wb") as f:
                pickle.dump(result, f)
            os.replace(tmp, path)
            return result
        return wrapper
    return decorator


# Rilascia il lock solo se e' ancora il nostro (operazione atomica in Redis)
_RELEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


def memoize_redis(client, use_lock=True, lock_ttl=30, ttl=3600, version=""):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = "step:" + fingerprint(func, args, kwargs, version)

            def compute():
                print(f"  [pid {os.getpid()}] MISS: eseguo {func.__name__}", flush=True)
                result = func(*args, **kwargs)
                client.set(key, pickle.dumps(result), ex=ttl)
                return result

            while True:
                cached = client.get(key)
                if cached is not None:
                    print(f"  [pid {os.getpid()}] HIT", flush=True)
                    return pickle.loads(cached)
                if not use_lock:
                    return compute()
                token = uuid.uuid4().hex
                if client.set(key + ":lock", token, nx=True, ex=lock_ttl):
                    try:
                        # double-checked locking: qualcuno potrebbe aver finito
                        cached = client.get(key)
                        return pickle.loads(cached) if cached is not None else compute()
                    finally:
                        client.eval(_RELEASE, 1, key + ":lock", token)
                time.sleep(0.2)  # un altro sta calcolando: aspetto
        return wrapper
    return decorator
