#!/usr/bin/env bash
# Deploy del servizio sync/async: Cloud Run + Pub/Sub.
# Richiede PROJECT_ID, REGION, BUCKET, REPO (vedi README).
#   bash deploy.sh            crea tutto
#   bash deploy.sh --delete   elimina servizio, topic, subscription, service account
set -euo pipefail
cd "$(dirname "$0")"

: "${PROJECT_ID:?non impostata}" "${REGION:?non impostata}"
: "${BUCKET:?non impostata}" "${REPO:?non impostata}"

SERVICE=lab8-api
TOPIC=lab8-jobs
RUN_SA="lab8-run@${PROJECT_ID}.iam.gserviceaccount.com"
PUSH_SA="lab8-push@${PROJECT_ID}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab8-api:v1"
G="--project=${PROJECT_ID}"

exists() { "$@" >/dev/null 2>&1; }

if [[ "${1:-}" == "--delete" ]]; then
    gcloud pubsub subscriptions delete lab8-worker $G --quiet || true
    gcloud pubsub subscriptions delete lab8-audit $G --quiet || true
    gcloud pubsub topics delete "$TOPIC" $G --quiet || true
    gcloud run services delete "$SERVICE" --region="$REGION" $G --quiet || true
    gcloud storage buckets remove-iam-policy-binding "gs://${BUCKET}" \
        --member="serviceAccount:${RUN_SA}" --role=roles/storage.objectUser >/dev/null || true
    gcloud iam service-accounts delete "$RUN_SA" $G --quiet || true
    gcloud iam service-accounts delete "$PUSH_SA" $G --quiet || true
    exit 0
fi

gcloud services enable run.googleapis.com pubsub.googleapis.com \
    artifactregistry.googleapis.com iam.googleapis.com $G

exists gcloud artifacts repositories describe "$REPO" --location="$REGION" $G ||
    gcloud artifacts repositories create "$REPO" --repository-format=docker \
        --location="$REGION" $G

for name in lab8-run lab8-push; do
    exists gcloud iam service-accounts describe "${name}@${PROJECT_ID}.iam.gserviceaccount.com" $G ||
        gcloud iam service-accounts create "$name" $G
done

exists gcloud pubsub topics describe "$TOPIC" $G ||
    gcloud pubsub topics create "$TOPIC" $G

sleep 15   # i nuovi service account impiegano qualche secondo a propagarsi
gcloud pubsub topics add-iam-policy-binding "$TOPIC" $G \
    --member="serviceAccount:${RUN_SA}" --role=roles/pubsub.publisher >/dev/null
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
    --member="serviceAccount:${RUN_SA}" --role=roles/storage.objectUser >/dev/null

gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
docker build --platform=linux/amd64 -t "$IMAGE" .
docker push "$IMAGE"

gcloud run deploy "$SERVICE" --image="$IMAGE" --region="$REGION" $G \
    --service-account="$RUN_SA" --no-allow-unauthenticated \
    --memory=1Gi --max-instances=3 \
    --set-env-vars="PROJECT_ID=${PROJECT_ID},BUCKET=${BUCKET},TOPIC=${TOPIC}"

URL=$(gcloud run services describe "$SERVICE" --region="$REGION" $G \
    --format="value(status.url)")
gcloud run services add-iam-policy-binding "$SERVICE" --region="$REGION" $G \
    --member="serviceAccount:${PUSH_SA}" --role=roles/run.invoker >/dev/null

# Due subscription sullo stesso topic: ognuna riceve tutti i messaggi (fan-out)
exists gcloud pubsub subscriptions describe lab8-worker $G ||
    gcloud pubsub subscriptions create lab8-worker --topic="$TOPIC" $G \
        --push-endpoint="${URL}/worker" --push-auth-service-account="$PUSH_SA" \
        --ack-deadline=60
exists gcloud pubsub subscriptions describe lab8-audit $G ||
    gcloud pubsub subscriptions create lab8-audit --topic="$TOPIC" $G

echo
echo "Servizio privato pronto. Per chiamarlo dal proprio computer:"
echo "  gcloud run services proxy ${SERVICE} --region=${REGION} --port=8081"
echo "  python ../local/client.py --url http://localhost:8081"
