"""
    python demo_memoize.py             # esegui due volte e confronta i tempi
    rm -rf .step_cache                 # svuota la cache
"""

import time

import torch

from memoize import memoize


def normalize(text):
    return text.lower()


@memoize()
def tokenize(texts, max_len=32):
    time.sleep(2)
    rows = [[ord(c) % 256 for c in normalize(t)[:max_len]] for t in texts]
    return torch.tensor([r + [0] * (max_len - len(r)) for r in rows])


@memoize()
def embed(tokens, dim=16):
    time.sleep(3)
    torch.manual_seed(42)
    with torch.no_grad():
        return torch.nn.Embedding(256, dim)(tokens).mean(dim=1)


if __name__ == "__main__":
    texts = ["Distributed Training", "GPU Memory", "Checkpointing"]
    for label, max_len in [("max_len=32", 32), ("stessi input", 32), ("max_len=64", 64)]:
        print(f"\n--- {label} ---")
        t0 = time.perf_counter()
        features = embed(tokenize(texts, max_len=max_len))
        print(f"  shape={tuple(features.shape)}  tempo={time.perf_counter() - t0:.2f}s")
