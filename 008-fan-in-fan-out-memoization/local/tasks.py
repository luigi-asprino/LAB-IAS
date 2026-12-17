"""Parte 3: modello e task asincrono (Celery, con Redis come broker)."""

import json
import os
import time

import redis
import torch
from celery import Celery

REDIS = os.environ.get("REDIS_URL", "redis://localhost:6379")
CHANNEL = "batch-completed"

app = Celery("lab8", broker=f"{REDIS}/0", backend=f"{REDIS}/1")
app.conf.task_track_started = True

torch.manual_seed(0)
model = torch.nn.Linear(20, 2)


def predict_rows(rows):
    with torch.no_grad():
        return model(torch.tensor(rows, dtype=torch.float32)).argmax(dim=1).tolist()


@app.task(bind=True)
def batch_predict(self, rows):
    predictions = []
    for i, row in enumerate(rows, 1):
        time.sleep(0.1)  # simula il costo per riga
        predictions += predict_rows([row])
        self.update_state(state="PROGRESS", meta={"done": i, "total": len(rows)})

    # Evento: chi e' interessato si mette in ascolto, il worker non sa chi sia
    event = {"job_id": self.request.id, "n_rows": len(rows)}
    redis.Redis.from_url(f"{REDIS}/2").publish(CHANNEL, json.dumps(event))
    return predictions
