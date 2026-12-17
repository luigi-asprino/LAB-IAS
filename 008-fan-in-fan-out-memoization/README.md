# Lezione 8 — Workflow: fan-out/fan-in, step memoization, sync/async

Tre pattern per comporre il lavoro di un sistema di machine learning:

1. **Fan-out / fan-in** — tanti step indipendenti in parallelo, poi un punto di raccolta.
2. **Step memoization** — non rieseguire uno step se codice, input e configurazione non sono cambiati.
3. **Sync / async ed eventi** — quando il chiamante aspetta, quando riceve un identificativo e ripassa,
   e come un evento raggiunge più consumatori.

Il filo conduttore: la **fingerprint** di un'operazione serve sia da chiave di cache sia da
idempotency key.

Slide: [Fan-out/Fan-in, Memoization, Sync/Async](https://docs.google.com/presentation/d/1AJtIQr2Oxsa2-mGAxo09o6LhJbwIuJnz1Z7pXH-lZ7I/edit?usp=sharing)

## Struttura

```
008-fan-in-fan-out-memoization/
├── local/
│   ├── pipeline.py         # 1A e 2A: DAG KFP con ParallelFor, Collected e cache
│   ├── memoize.py          # 2B: memoization a mano (filesystem e Redis con lock)
│   ├── demo_memoize.py     # 2B: hit, miss, invalidazione
│   ├── demo_stampede.py    # 2C: 8 processi, stesso step
│   ├── api.py, tasks.py    # 3A: FastAPI + Celery
│   ├── client.py           # 3A e 3B: client sincrono e asincrono
│   ├── subscriber.py       # 3A: consumatore di eventi idempotente
│   ├── docker-compose.yml  # Redis, worker, API
│   └── Dockerfile
└── gcp/
    ├── run_pipeline.py     # 1B e 2D: la stessa pipeline su Vertex AI
    ├── service.py          # 3B: Cloud Run + Pub/Sub
    ├── deploy.sh           # 3B: crea ed elimina le risorse
    └── Dockerfile
```

## Percorso consigliato

| Parte | Cosa fare | Dove |
|---|---|---|
| 1A | Fan-out/fan-in con il runner locale di KFP | locale |
| 1B | La stessa pipeline su Vertex AI Pipelines | GCP |
| 2A | Cache degli step di KFP | locale |
| 2B–2C | Fingerprint scritta a mano e cache stampede | locale |
| 2D | Execution caching di Vertex AI | GCP |
| 3A | Sincrono, asincrono, eventi: FastAPI, Celery, Redis | locale |
| 3B | Sincrono, asincrono, eventi: Cloud Run e Pub/Sub | GCP |

## Setup locale

Serve Docker (per Redis e per la parte 3A).

```bash
conda create -n lab-ias-l8 python=3.11 -y
conda activate lab-ias-l8
cd local/
pip install -r requirements.txt
```

## Parte 1 — Fan-out / Fan-in

### 1A — Locale

```bash
python pipeline.py --no-cache
```

`preprocess` gira una volta, `ParallelFor` lancia un `train` per ogni learning rate (**fan-out**),
`select_best` riceve con `dsl.Collected` le metriche di tutti i branch (**fan-in**).

Da osservare:

- `select_best` parte solo dopo l'ultimo `train`: il fan-in è una barriera.
- Il runner locale esegue **al massimo 2 task in parallelo**, anche se il DAG dichiara
  `parallelism=4`. Su Vertex AI il limite è quello del DAG.
- Il report è in `local_outputs/<run>/select-best/report`.

Esercizi:

1. In `select_best` aggiungete media e deviazione standard dell'accuracy.
2. Fate fallire il branch con `lr=0.1` (per esempio con un `raise`). Cosa succede a `select_best`?
   Che cosa resta in cache alla riesecuzione?

## Parte 2 — Step memoization

### 2A — La cache di KFP, in locale

```bash
rm -rf local_outputs
python pipeline.py                                 # calcola tutto
python pipeline.py                                 # non calcola nulla
python pipeline.py --lrs 0.001 0.01 0.1 0.3        # solo il nuovo branch e il fan-in
python pipeline.py --data-version v2               # tutto da capo
```

Il runner locale **non stampa un messaggio di cache hit**: lo step saltato semplicemente non
compare tra gli `Executing task`. Confrontate anche il tempo totale.

Esercizi:

1. Aggiungete un commento dentro `train` e rieseguite. Quali step vengono ricalcolati? Perché?
2. Con `--data-version v2` i dati generati sono identici, eppure si ricalcola tutto. Che cosa
   entra nella chiave di `train`: il contenuto del dataset o il suo percorso?
3. In `train` commentate la scrittura del file `metrics.path` e rieseguite due volte. Perché `train`
   non viene più preso dalla cache?

### 2B — La fingerprint scritta a mano

```bash
python demo_memoize.py
python demo_memoize.py        # tutto HIT
```

Esercizi:

1. In `demo_memoize.py` cambiate la funzione `normalize` (per esempio `text.upper()`). La cache
   viene invalidata? Correggete il problema.
2. Che cosa succede se uno step legge un file di cui riceve solo il percorso, e il file cambia?
3. Quale step della vostra pipeline di progetto **non** andrebbe memoizzato?

### 2C — Cache stampede

```bash
docker compose up -d redis
python demo_stampede.py --no-lock     # 8 esecuzioni
python demo_stampede.py               # 1 esecuzione
```

Il lock è `SET chiave token NX EX ttl`; dopo averlo preso si ricontrolla la cache
(*double-checked locking*). Domanda: che cosa succede se lo step dura più di `lock_ttl`?

## Parte 3 — Sync, async, eventi

### 3A — Locale

Terminale 1:

```bash
docker compose up --build
```

Terminali 2 e 3 (due subscriber sullo stesso canale):

```bash
python subscriber.py deploy
python subscriber.py audit
```

Terminale 4:

```bash
python client.py
```

Da osservare:

- `/predict` risponde nella stessa richiesta; `/batch` risponde `202` con un `job_id`.
- La richiesta ripetuta ottiene **lo stesso** `job_id`: la chiave è la fingerprint del contenuto
  (o l'header `Idempotency-Key`).
- Entrambi i subscriber ricevono l'evento.
- Redis Pub/Sub non conserva i messaggi: fermate `audit`, lanciate il client, riavviatelo.

Esercizi:

1. `docker compose stop worker`, poi `python client.py`: in quale stato resta il job?
2. Aggiungete `DELETE /batch/{job_id}` usando `AsyncResult.revoke()`.

A fine prova: `docker compose down`.

## Su GCP

### Configurazione

Nessun file contiene valori di un progetto specifico. Impostate le variabili una volta
(conviene salvarle in `env.sh` e fare `source env.sh`):

```bash
export PROJECT_ID="<ID_DEL_PROGETTO_GCP>"
export REGION="europe-west4"
export BUCKET="<NOME_DEL_BUCKET>"        # senza gs://, nella regione $REGION
export REPO="lab8-repo"

gcloud config set project $PROJECT_ID
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com storage.googleapis.com
# solo se il bucket non esiste
gcloud storage buckets create gs://$BUCKET --location=$REGION
```

### 1B e 2D — Vertex AI Pipelines

```bash
cd gcp/
pip install -r requirements.txt
python run_pipeline.py                              # calcola tutto
python run_pipeline.py                              # step ripresi dalla cache
python run_pipeline.py --lrs 0.001 0.01 0.1 0.3     # solo il nuovo branch e il fan-in
```

Nella console (Vertex AI → Pipelines) gli step ripresi dalla cache sono contrassegnati nel grafo.
La prima esecuzione richiede diversi minuti: ogni step avvia un container e installa le dipendenze.
Lanciatela **prima** di studiare il codice.

La cache di Vertex AI è indicizzata su input, definizione degli output e specifica del componente
(immagine, comando, argomenti, variabili d'ambiente), ed è condivisa solo tra pipeline con lo
stesso nome. Si disattiva per job (`enable_caching=False`) o per step
(`task.set_caching_options(False)`).

Il job usa il service account di default di Compute Engine, che deve poter usare Vertex AI e
scrivere nel bucket.

### 3B — Cloud Run e Pub/Sub

```
client ── POST /batch ──▶ Cloud Run ── publish ──▶ topic lab8-jobs
                                                     ├─▶ lab8-worker (push → /worker → GCS)
                                                     └─▶ lab8-audit  (pull)
```

```bash
cd gcp/                        # Docker deve essere in esecuzione
bash deploy.sh
```

Il servizio è privato: si raggiunge con il proxy autenticato di gcloud.

```bash
gcloud run services proxy lab8-api --region=$REGION --port=8081     # terminale 1
python ../local/client.py --url http://localhost:8081              # terminale 2
```

Leggete i messaggi arrivati alla seconda subscription e i log del worker:

```bash
gcloud pubsub subscriptions pull lab8-audit --auto-ack --limit=5
gcloud run services logs read lab8-api --region=$REGION --limit=30
```

Da osservare: a differenza di Redis, Pub/Sub conserva il messaggio finché non viene confermato e lo
consegna **almeno una volta**. Per questo il worker scrive il risultato con
`if_generation_match=0`.

Domanda: Celery+Redis e Pub/Sub non sono equivalenti a Cloud Tasks. Quando scegliereste
Cloud Tasks?

## Pulizia

```bash
cd gcp/
bash deploy.sh --delete
gcloud storage rm -r gs://$BUCKET/lab8        # cancella anche la cache degli artefatti
gcloud artifacts repositories delete $REPO --location=$REGION
```

Per l'inventario completo delle risorse vedere il
[README principale](../README.md#eliminare-le-risorse-a-pagamento).
