#  Sharded Service Pattern

**Slide della lezione:** [007-Sharded Service Pattern (Google Slides)](https://docs.google.com/presentation/d/1-mqgv_BlUVaSM9nenHmCQBu8WZTQJVF-XTz4SMXBXSw/edit?usp=sharing)

## Panoramica

Questa lezione affronta il problema del **serving di modelli di grandi dimensioni**:
come eseguire l'inferenza quando i pesi di un modello non entrano in una singola GPU
(o in una singola macchina).

La soluzione è il **layer sharding**: il modello viene suddiviso in partizioni
(*shard*) di layer contigui, ognuna ospitata da un processo indipendente.
Le richieste attraversano gli shard in sequenza, come in una pipeline.

> **Semplificazione:** il modello del laboratorio non ha *positional encoding*,
> quindi non tiene conto dell'ordine dei token. Per osservare il pattern di sharding
> non è rilevante; in un Transformer reale andrebbe aggiunto nello shard 0.

**Collegamento con le lezioni precedenti**

| Lezione | Pattern | Riuso in L7 |
|---------|---------|-------------|
| L4 | Containerizzazione + Custom Job | Dockerfile e Artifact Registry |
| L5 | Parameter Server | Confronto architetturale (star vs catena) |
| L5 | Collective Communication | Confronto (all-reduce vs pipeline) |
| L6 | Fault Tolerance + Checkpoint | Domanda di approfondimento sulla resilienza |

---

## Struttura del repository

```
007-sharded-service/
├── local/
│   ├── model.py              # ShardedTransformer: Transformer partizionabile
│   ├── shard_server.py       # Server Flask per ogni shard
│   ├── client.py             # Client di test e benchmark
│   ├── run_local.sh          # Avvia N shard localmente sulle porte 8080+
│   └── requirements.txt
└── gcp/
    ├── Dockerfile            # Immagine unica, parametrizzata via env
    └── deploy.sh             # Build, push e deploy su Cloud Run
```

---

## In Locale

### Prerequisiti

```bash
cd local/
pip install -r requirements.txt
```

Verifica che il modello funzioni correttamente:

```bash
python model.py
# Atteso:
# Shard 0: ShardedTransformer(shard=0/2, layer=0-3, embedding=sì, head=no, ...)
# Shard 1: ShardedTransformer(shard=1/2, layer=4-7, embedding=no, head=sì, ...)
# Smoke test: OK
```

---

### Avvio della pipeline con 2 shard

Avvia entrambi gli shard con lo script automatico:

```bash
./run_local.sh 2
```

Lo script avvia i processi in ordine inverso (prima shard 1, poi shard 0) e
configura automaticamente `NEXT_SHARD_URL`.

Log in tempo reale in un secondo terminale:

```bash
tail -f /tmp/shard_0.log /tmp/shard_1.log
```

Verifica che entrambi gli shard siano pronti:

```bash
curl http://localhost:8080/health | python3 -m json.tool
curl http://localhost:8081/health | python3 -m json.tool
```

---

### Prima richiesta di inferenza

In un altro terminale (mentre `run_local.sh` è ancora in esecuzione):

```bash
python client.py --mode single
```

Output atteso:

```
[health] Shard 0 OK — ShardedTransformer(shard=0/2, layer=0-3, ...)

=== Test singola richiesta → http://localhost:8080 ===
Input: batch=1, seq_len=16
Token IDs (prima sequenza, primi 5 token): [101, 15234, 8876, ...]

Output (logit): [[0.123, -0.456]]

Latenza lato client:  38.4 ms
Latenza pipeline:     35.1 ms
Tempo per shard:      [12.3, 12.9] ms
  Shard più lento:    shard 1 (12.9 ms)
```

Osservazioni da discutere:
- Uno shard è sistematicamente più lento dell'altro? Ripetete la richiesta più volte.  
  *(`shard_times_ms` misura solo il forward locale. I due shard hanno 4 blocchi
  ciascuno, e il costo di embedding e head è piccolo: ci si aspettano tempi simili.
  Differenze occasionali dipendono dal warm-up e dalla contesa della CPU.)*
- Perché la latenza pipeline è maggiore della somma dei tempi per shard?  
  *(Il resto è serializzazione e deserializzazione JSON dei tensori e
  trasporto HTTP tra gli shard.)*
- Quanta è la differenza tra latenza lato client e latenza pipeline?  
  *(È il round-trip HTTP client→shard 0, compresa la codifica e decodifica
  di richiesta e risposta lato client.)*

---

### Benchmark sequenziale

```bash
python client.py --mode bench --n 30
```

Output atteso (valori indicativi su CPU):

```
=== Benchmark: 30 richieste, concorrenza=1, → http://localhost:8080 ===
  Completate 5/30 richieste...
  ...
─────────────────────────────────────────────
  Richieste:   30/30 OK  (0 errori)
  Latenza media:   35.2 ms
  Latenza mediana: 34.8 ms
  p95:             42.1 ms
  p99:             45.3 ms
  Min / Max:       31.2 / 48.7 ms
  Throughput:      27.4 req/s  (wall-clock 1.09s)
─────────────────────────────────────────────
```

---

### Benchmark concorrente

Senza chiudere la pipeline, misura l'effetto della concorrenza:

```bash
# Sequenziale (baseline)
python client.py --mode bench --n 40 --concurrency 1

# 2 richieste in parallelo
python client.py --mode bench --n 40 --concurrency 2

# 4 richieste in parallelo
python client.py --mode bench --n 40 --concurrency 4
```

Tabella di risultati attesa (i valori dipendono dalla macchina):

| Concorrenza | Latenza media | Throughput |
|-------------|---------------|------------|
| 1           | ~35 ms        | ~27 req/s  |
| 2           | ~38 ms        | ~50 req/s  |
| 4           | ~45 ms        | ~80 req/s  |

Domanda: il throughput scala linearmente? Se no, qual è il collo di bottiglia?

---

### Confronto 2 shard vs 4 shard

Avvia una seconda pipeline con 4 shard su porte diverse:

```bash
# In un nuovo terminale
BASE_PORT=9080 ./run_local.sh 4
```

Poi confronta:

```bash
python client.py --mode compare \
    --url-1 http://localhost:8080 \
    --url-2 http://localhost:9080 \
    --n 30
```

Domanda: la latenza aumenta o diminuisce passando da 2 a 4 shard?
Scomponi la latenza in:
- **compute**: meno layer per shard → riduce
- **rete**: più hop HTTP → aumenta

---

### Ispezione del tensore di attivazione

Capire quanto pesa il tensore che viaggia in rete tra shard:

```python
# Da Python interattivo
import requests
resp = requests.get("http://localhost:8080/info").json()
print(f"Parametri totali shard 0: {resp['param_count']:,}")
print(f"Dimensione modello shard 0: {resp['param_mb']} MB")

# Come cresce il tensore di attivazione con batch e lunghezza della sequenza
for batch, seq in [(1, 16), (8, 16), (1, 64), (8, 64)]:
    resp = requests.get("http://localhost:8080/info",
                        params={"batch_size": batch, "seq_len": seq}).json()
    print(f"batch={batch}, seq_len={seq}: {resp['activation_kb']} KB")
```

Poi misurate l'effetto sulla latenza, confrontando le due esecuzioni:

```bash
python client.py --mode bench --n 10
SEQ_LEN=64 BATCH_SIZE=8 python client.py --mode bench --n 10
```

---

## Su GCP (Cloud Run)

Ogni shard viene deployato come service Cloud Run indipendente (`lab07-shard-0`,
`lab07-shard-1`, ...), a partire dalla stessa immagine Docker.

### Prerequisiti

- Google Cloud CLI e Docker installati, con Docker in esecuzione
- Bash 4 o successivo. Su macOS quello di sistema è il 3.2: installarne uno recente
  (`brew install bash`)

Aprite `gcp/deploy.sh` e sostituite il valore di `PROJECT` con l'ID del vostro progetto.
Poi configurate l'ambiente:

```bash
export PROJECT_ID="<ID_DEL_PROGETTO_GCP>"    # lo stesso scritto in deploy.sh
export REGION="europe-west4"

gcloud auth login
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com
gcloud auth configure-docker ${REGION}-docker.pkg.dev

# Solo se il repository ias-repo non esiste ancora
gcloud artifacts repositories create ias-repo \
    --repository-format=docker --location=$REGION
```

### Deploy

```bash
cd gcp/                                        # lo script va lanciato da qui
export DOCKER_DEFAULT_PLATFORM=linux/amd64     # necessario sui Mac con chip Apple
bash deploy.sh                                 # 2 shard
```

Al termine lo script stampa l'URL di ogni shard. Il punto di ingresso è lo shard 0.

### Test e benchmark

```bash
cd ../local/
export ROUTER_URL=$(gcloud run services describe lab07-shard-0 \
    --region=$REGION --format="value(status.url)")

python client.py --mode single
python client.py --mode bench --n 30
```

### Passare a 4 shard

I service hanno gli stessi nomi, quindi il nuovo deploy sostituisce quello a 2 shard:
annotate i risultati del benchmark **prima** di procedere.

```bash
cd ../gcp/
N_SHARDS=4 bash deploy.sh
```

Ripetete il benchmark e confrontate. Per tornare da 4 a 2 shard eliminate prima i
service, altrimenti `lab07-shard-2` e `lab07-shard-3` restano attivi.

### Pulizia

I service sono creati con `--min-instances=1`: **consumano crediti anche senza richieste**.
A fine esercitazione eliminateli:

```bash
cd ../gcp/
bash deploy.sh --delete

# Controllo: non deve comparire alcun service lab07-shard-*
gcloud run services list --region=$REGION
```

L'immagine resta in Artifact Registry: per eliminarla si veda il
[README principale](../README.md#eliminare-le-risorse-a-pagamento).

---

## Architettura della pipeline

```
Client HTTP
    │
    │  POST /forward {"token_ids": [[101, 2054, ...]]}
    ▼
┌──────────────────────────────────────┐
│  Shard 0                             │
│  - Embedding: token → vettore 256D   │
│  - TransformerBlock ×4               │
│  Porta 8080 / Cloud Run service      │
└──────────────────────┬───────────────┘
                       │
                       │  POST /forward {"tensor": {"data": [...], "dtype": "float32"}}
                       │  (~16 KB per richiesta con batch=1, seq=16, d_model=256)
                       ▼
┌──────────────────────────────────────┐
│  Shard 1                             │
│  - TransformerBlock ×4               │
│  - Head: vettore CLS → logit         │
│  Porta 8081 / Cloud Run service      │
└──────────────────────┬───────────────┘
                       │
                       │  {"output": [[0.12, -0.34]], "latency_ms": 35.1}
                       ▼
                    Client
```

---

## Domande di discussione

- **Pipeline bubble**: in questa implementazione ogni richiesta attraversa gli shard
   in sequenza. Come si potrebbe sfruttare la pipeline bubble sovrapponendo
   l'elaborazione di più richieste? (Suggerimento: micro-batching.)

- **Serializzazione**: usiamo JSON per trasportare i tensori tra shard.
   Con batch=1, seq=16, d\_model=256, il tensore è ~16 KB come dati binari
   ma ~85 KB come JSON. Quale formato binario useresti in produzione?
   (Protocol Buffers, Apache Arrow, pickled tensors — pro e contro di ciascuno.)
