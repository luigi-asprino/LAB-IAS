#!/usr/bin/env bash
# =============================================================================
# elastic_vms.sh — Elasticity su GCP: torchrun elastico su due Spot VM
#                  di Compute Engine (Lezione 6, Parte 2B)
# =============================================================================
#
# Perché Compute Engine e non Vertex AI?
#   In un Custom Job di Vertex AI il numero di repliche (replicaCount) è
#   fisso: Vertex AI può riavviare il job, ma non aggiunge né toglie nodi.
#   Per vedere l'elasticity serve uno strato di infrastruttura in cui il
#   numero di nodi cambia davvero: qui lo facciamo a mano, avviando e
#   fermando una VM.
#
# Architettura:
#   - due Spot VM (lab06-node-a, lab06-node-b) con Container-Optimized OS
#   - su ciascuna gira lo stesso container (immagine della Parte 1B) con
#     torchrun --nnodes=1:2 e train_elastic.py
#   - rendezvous c10d ospitato su node-a (porta 29400)
#   - checkpoint su GCS (CKPT_TO_GCS=1), condiviso tra i nodi
#
# Prerequisiti:
#   - immagine lab06-spot:v1 già pushata (Parte 1B, include train_elastic.py)
#   - rete "default" con la regola default-allow-internal (traffico tra le
#     VM della stessa rete), presente nei progetti nuovi
#   - variabili esportate:
#       export PROJECT_ID=<progetto> REGION=europe-west4 ZONE=europe-west4-a
#       export REPO=lab6-repo BUCKET=<bucket> RUN_ID=lezione6-elastic
#
# Uso:
#   bash elastic_vms.sh start-a     # crea node-a: parte da solo (world_size=1)
#   bash elastic_vms.sh logs a      # segui i log di node-a
#   bash elastic_vms.sh start-b     # crea/avvia node-b: scale up (world_size=2)
#   bash elastic_vms.sh stop-b      # ferma node-b = preemption simulata: scale down
#   bash elastic_vms.sh start-b     # riavvia node-b: di nuovo scale up
#   bash elastic_vms.sh delete      # elimina entrambe le VM (da fare SEMPRE alla fine)
#
# Fermare una Spot VM è il modo indicato dalla documentazione di Compute
# Engine per simularne la preemption.
# =============================================================================
set -euo pipefail

: "${PROJECT_ID:?esporta PROJECT_ID}" "${REGION:?esporta REGION}" "${ZONE:?esporta ZONE}"
: "${REPO:?esporta REPO}" "${BUCKET:?esporta BUCKET}"
RUN_ID="${RUN_ID:-lezione6-elastic}"
MACHINE="${MACHINE:-e2-standard-4}"
N_EPOCHS="${N_EPOCHS:-60}"
BATCH_SLEEP="${BATCH_SLEEP:-0.05}"

IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab06-spot:v1"
NODE_A="lab06-node-a"
NODE_B="lab06-node-b"
# Il nome breve della VM è risolto dal DNS interno di Compute Engine
RDZV_ENDPOINT="${NODE_A}:29400"

GC=(gcloud --project="${PROJECT_ID}" --quiet)

create_node() {
  local name="$1"
  "${GC[@]}" compute instances create-with-container "${name}" \
    --zone="${ZONE}" \
    --machine-type="${MACHINE}" \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --scopes=cloud-platform \
    --container-image="${IMAGE}" \
    --container-restart-policy=never \
    --container-command=torchrun \
    --container-arg=--nnodes=1:2 \
    --container-arg=--nproc-per-node=1 \
    --container-arg=--max-restarts=5 \
    --container-arg=--rdzv-backend=c10d \
    --container-arg="--rdzv-endpoint=${RDZV_ENDPOINT}" \
    --container-arg=--rdzv-id="${RUN_ID}" \
    --container-arg=train_elastic.py \
    --container-env="USE_SYNTHETIC=1,CKPT_TO_GCS=1,GCS_BUCKET=${BUCKET},RUN_ID=${RUN_ID},N_EPOCHS=${N_EPOCHS},BATCH_SLEEP=${BATCH_SLEEP},PYTHONUNBUFFERED=1,TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1"
}

start_node() {
  local name="$1"
  if "${GC[@]}" compute instances describe "${name}" --zone="${ZONE}" >/dev/null 2>&1; then
    echo "[elastic] avvio ${name} (esiste già)"
    "${GC[@]}" compute instances start "${name}" --zone="${ZONE}"
  else
    echo "[elastic] creo ${name}"
    create_node "${name}"
  fi
}

logs() {
  local name="$1"
  # Il container gira con Docker sulla VM (Container-Optimized OS)
  "${GC[@]}" compute ssh "${name}" --zone="${ZONE}" \
    --command="docker logs -f \$(docker ps -q --filter ancestor=${IMAGE} | head -1)"
}

case "${1:-}" in
  start-a) start_node "${NODE_A}" ;;
  start-b) start_node "${NODE_B}" ;;
  stop-b)  echo "[elastic] fermo ${NODE_B} (preemption simulata)"
           "${GC[@]}" compute instances stop "${NODE_B}" --zone="${ZONE}" ;;
  logs)    logs "lab06-node-${2:?specifica a oppure b}" ;;
  delete)  "${GC[@]}" compute instances delete "${NODE_A}" "${NODE_B}" --zone="${ZONE}" || true ;;
  *) echo "uso: $0 {start-a|start-b|stop-b|logs a|logs b|delete}"; exit 1 ;;
esac
