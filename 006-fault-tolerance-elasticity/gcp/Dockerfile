# =============================================================================
# Dockerfile — Lezione 6: Elasticity e Fault-Tolerance con Spot VM
# =============================================================================
#
# Nota sul preavviso di preemption:
#   Compute Engine avvisa la Spot VM prima di reclamarla; il periodo di
#   shutdown è best effort, fino a ~30 secondi. train_spot.py riceve
#   SIGTERM e salva un checkpoint di emergenza al termine del batch corrente.
#   Con modelli grandi (GB) l'upload può non stare nel preavviso: servono
#   checkpoint periodici più frequenti o asincroni.
#
# CMD in forma "exec" (lista JSON): python è il PID 1 del container e riceve
# direttamente SIGTERM. Con la forma shell (CMD python train_spot.py) il
# segnale arriverebbe a /bin/sh e non al processo di training.
#
# Build e push (variabili come in job_config.yaml):
#   export PROJECT_ID="<ID_DEL_PROGETTO_GCP>" REGION=europe-west4 REPO=lab6-repo
#   cp ../local/*.py .
#   docker build -t ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab06-spot:v1 .
#   docker push ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab06-spot:v1
#
# Test locale (senza GCS):
#   docker run --rm -e USE_SYNTHETIC=1 -e N_EPOCHS=10 \
#     ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab06-spot:v1
# =============================================================================

FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py .

# Valori di default: GCS_BUCKET e RUN_ID arrivano dal job_config.yaml
ENV PYTHONUNBUFFERED="1" \
    USE_SYNTHETIC="1" \
    N_SAMPLES="4000" \
    N_FEATURES="128" \
    BATCH_SIZE="128" \
    N_EPOCHS="20" \
    LR="0.05" \
    CHECKPOINT_INTERVAL="1" \
    RUN_ID="lezione6"

CMD ["python", "train_spot.py"]
