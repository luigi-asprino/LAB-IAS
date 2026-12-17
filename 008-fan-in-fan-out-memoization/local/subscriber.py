"""
Subscriber dell'evento "batch completato".

    python subscriber.py deploy
    python subscriber.py audit     # in un altro terminale: riceve gli stessi eventi

La consegna di un evento puo' ripetersi: l'effetto viene applicato una volta
sola per (subscriber, job_id).
"""

import json
import sys

import redis

from tasks import CHANNEL, REDIS

name = sys.argv[1] if len(sys.argv) > 1 else "deploy"
r = redis.Redis.from_url(f"{REDIS}/2", decode_responses=True)


def handle(event):
    if not r.set(f"done:{name}:{event['job_id']}", 1, nx=True, ex=3600):
        print(f"[{name}] duplicato ignorato: {event['job_id']}")
        return
    print(f"[{name}] gestisco {event}")


pubsub = r.pubsub()
pubsub.subscribe(CHANNEL)
print(f"[{name}] in ascolto su '{CHANNEL}' (Ctrl+C per uscire)")
for message in pubsub.listen():
    if message["type"] == "message":
        handle(json.loads(message["data"]))
