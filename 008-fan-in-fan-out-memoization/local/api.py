"""
Parte 3: stessa operazione (inferenza), in modo sincrono e asincrono.

    POST /predict          risposta nella stessa richiesta
    POST /batch            202 + job_id, il lavoro lo fa il worker
    GET  /batch/{job_id}   polling
"""

import hashlib
import json
import uuid

import redis
from celery.result import AsyncResult
from fastapi import FastAPI, Header
from pydantic import BaseModel

from tasks import REDIS, app as celery_app, batch_predict, predict_rows

app = FastAPI(title="Lab 8: sync / async")
store = redis.Redis.from_url(f"{REDIS}/2", decode_responses=True)


class Row(BaseModel):
    features: list[float]


class Batch(BaseModel):
    rows: list[list[float]]


@app.post("/predict")
def predict(req: Row):
    return {"prediction": predict_rows([req.features])[0]}


@app.post("/batch", status_code=202)
def batch(req: Batch, idempotency_key: str | None = Header(default=None)):
    # Senza chiave esplicita uso la fingerprint del contenuto
    key = idempotency_key or hashlib.sha256(
        json.dumps(req.rows).encode()).hexdigest()
    job_id = str(uuid.uuid4())
    # SET NX: solo la prima richiesta con questa chiave sottomette il job
    if not store.set(f"idem:{key}", job_id, nx=True, ex=3600):
        return {"job_id": store.get(f"idem:{key}"), "duplicate": True}
    try:
        batch_predict.apply_async(args=[req.rows], task_id=job_id)
    except Exception:
        store.delete(f"idem:{key}")  # il client deve poter riprovare
        raise
    return {"job_id": job_id, "duplicate": False}


@app.get("/batch/{job_id}")
def status(job_id: str):
    res = AsyncResult(job_id, app=celery_app)
    out = {"job_id": job_id, "state": res.state}
    if res.state == "PROGRESS":
        out["progress"] = res.info
    elif res.state == "SUCCESS":
        out["predictions"] = res.result
    elif res.state == "FAILURE":
        out["error"] = str(res.result)
    return out
