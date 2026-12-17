"""
    python client.py                                  # API locale
    python client.py --url http://localhost:8081      # API su Cloud Run via proxy
"""

import argparse
import random
import time

import requests

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--rows", type=int, default=40)
a = p.parse_args()

rows = [[random.random() for _ in range(20)] for _ in range(a.rows)]

t0 = time.time()
r = requests.post(f"{a.url}/predict", json={"features": rows[0]}, timeout=60)
r.raise_for_status()
print(f"SYNC   {r.json()}  in {time.time() - t0:.2f}s")

t0 = time.time()
r = requests.post(f"{a.url}/batch", json={"rows": rows}, timeout=60)
r.raise_for_status()
job = r.json()
print(f"ASYNC  accettato ({r.status_code}) in {time.time() - t0:.2f}s: {job}")

again = requests.post(f"{a.url}/batch", json={"rows": rows}, timeout=60).json()
print(f"RETRY  stessa richiesta: {again}")

while True:
    s = requests.get(f"{a.url}/batch/{job['job_id']}", timeout=60).json()
    print("  ", s["state"], s.get("progress", ""))
    if s["state"] in ("SUCCESS", "FAILURE"):
        break
    time.sleep(1)
print(f"ASYNC  completato in {time.time() - t0:.2f}s")
