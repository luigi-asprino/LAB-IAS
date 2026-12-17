"""
Pattern sincrono/asincrono su Cloud Run + Pub/Sub.

    POST /predict          sincrono
    POST /batch            pubblica su Pub/Sub e risponde subito 202
    POST /worker           chiamato dalla subscription push
    GET  /batch/{job_id}   il risultato e' un oggetto su Cloud Storage

job_id e' la fingerprint della richiesta, usata come idempotency key: Pub/Sub
consegna "almeno una volta", quindi lo stesso messaggio puo' arrivare due volte.
"""

import base64
import hashlib
import json
import os

import torch
from fastapi import FastAPI, HTTPException, Request
from google.api_core.exceptions import PreconditionFailed
from google.cloud import pubsub_v1, storage
from pydantic import BaseModel

PROJECT = os.environ["PROJECT_ID"]
TOPIC = os.environ.get("TOPIC", "lab8-jobs")
bucket = storage.Client(project=PROJECT).bucket(os.environ["BUCKET"])
publisher = pubsub_v1.PublisherClient()
topic_path = publisher.topic_path(PROJECT, TOPIC)

torch.manual_seed(0)
model = torch.nn.Linear(20, 2)
app = FastAPI(title="Lab 8: sync / async su Cloud Run")


class Row(BaseModel):
    features: list[float]


class Batch(BaseModel):
    rows: list[list[float]]


def predict_rows(rows):
    with torch.no_grad():
        return model(torch.tensor(rows, dtype=torch.float32)).argmax(dim=1).tolist()


def result_blob(job_id):
    return bucket.blob(f"lab8/results/{job_id}.json")


@app.post("/predict")
def predict(req: Row):
    return {"prediction": predict_rows([req.features])[0]}


@app.post("/batch", status_code=202)
def batch(req: Batch):
    body = json.dumps(req.rows).encode()
    job_id = hashlib.sha256(body).hexdigest()[:32]
    if result_blob(job_id).exists():
        return {"job_id": job_id, "duplicate": True}
    publisher.publish(topic_path, body, job_id=job_id).result(timeout=30)
    return {"job_id": job_id, "duplicate": False}


@app.post("/worker", status_code=204)
async def worker(request: Request):
    message = (await request.json())["message"]
    job_id = message["attributes"]["job_id"]
    blob = result_blob(job_id)
    if blob.exists():
        print(f"duplicato ignorato: {job_id}")
        return
    rows = json.loads(base64.b64decode(message["data"]))
    try:
        # if_generation_match=0: scrive solo se l'oggetto non esiste ancora
        blob.upload_from_string(
            json.dumps(predict_rows(rows)), if_generation_match=0)
        print(f"job completato: {job_id} ({len(rows)} righe)")
    except PreconditionFailed:
        print(f"duplicato concorrente ignorato: {job_id}")


@app.get("/batch/{job_id}")
def status(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(400, "job_id non valido")
    blob = result_blob(job_id)
    if not blob.exists():
        return {"job_id": job_id, "state": "PENDING"}
    return {"job_id": job_id, "state": "SUCCESS",
            "predictions": json.loads(blob.download_as_bytes())}
