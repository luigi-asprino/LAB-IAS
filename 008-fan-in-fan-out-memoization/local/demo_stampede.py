"""
Cache stampede: 8 processi chiedono nello stesso istante lo stesso step.

    docker compose up -d redis
    python demo_stampede.py --no-lock      # tutti calcolano
    python demo_stampede.py                # calcola uno solo
"""

import argparse
import multiprocessing as mp
import time

import redis

from memoize import memoize_redis

URL = "redis://localhost:6379/3"


def worker(use_lock, barrier):
    client = redis.Redis.from_url(URL)

    @memoize_redis(client, use_lock=use_lock)
    def expensive_step(n):
        client.incr("executions")
        time.sleep(3)
        return n * n

    barrier.wait()  # partono tutti insieme
    expensive_step(12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-lock", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    client = redis.Redis.from_url(URL)
    client.flushdb()  # il db 3 e' usato solo da questa demo
    barrier = mp.Barrier(a.workers)
    procs = [mp.Process(target=worker, args=(not a.no_lock, barrier))
             for _ in range(a.workers)]
    t0 = time.time()
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    print(f"\nEsecuzioni dello step: {int(client.get('executions'))}"
          f" su {a.workers} richieste ({time.time() - t0:.1f}s)")
