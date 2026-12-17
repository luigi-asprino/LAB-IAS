FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir fastapi uvicorn google-cloud-pubsub google-cloud-storage
COPY service.py ./
CMD exec uvicorn service:app --host 0.0.0.0 --port ${PORT:-8080}
