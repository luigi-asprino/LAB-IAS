# Lezione 06 — Fault-Tolerance ed Elasticity

Due proprietà di un job di training distribuito:

1. **Fault-tolerance** — il job sopravvive alla perdita di un worker (preemption di una Spot VM, crash) e riprende dall'ultimo checkpoint.
2. **Elasticity** — il job continua con un numero di worker che cambia nel tempo, tra un minimo e un massimo (`torchrun --nnodes=MIN:MAX`).

In entrambi i casi lo stato del training vive fuori dal processo, in un checkpoint, e il codice deve poter ripartire in qualsiasi momento.

Slide: [Elasticity e Fault-Tolerance](https://docs.google.com/presentation/d/18T0Dr9P-jChl8iMX8pD0a9X73rmnRsju1BS51RMphjI/edit?usp=sharing)

## Struttura

```
006-fault-tolerance-elasticity/
├── local/
│   ├── checkpoint.py      # save/load del checkpoint (locale e GCS), scrittura atomica
│   ├── train_spot.py      # fault-tolerance: SIGTERM → flag → checkpoint di emergenza
│   ├── train_elastic.py   # elasticity: DDP con torchrun elastico
│   ├── model.py           # MLP
│   ├── dataset.py         # dataset sintetico o GCS; sampler riproducibile/distribuito
│   └── requirements.txt
└── gcp/
    ├── Dockerfile         # immagine unica per 1B e 2B
    ├── job_config.yaml    # 1B: Custom Job Vertex AI su Spot VM (template envsubst)
    ├── elastic_vms.sh     # 2B: torchrun elastico su due Spot VM di Compute Engine
    └── requirements.txt
```

## Configurazione

Come nelle lezioni 4 e 5, nessun file contiene valori di un progetto specifico: progetto, regione, bucket
e repository si impostano **una volta** con questo blocco e tutti i comandi e gli script li leggono
dall'ambiente.

```bash
export PROJECT_ID="<ID_DEL_PROGETTO_GCP>"
export REGION="europe-west4"
export ZONE="europe-west4-a"
export BUCKET="<NOME_DEL_BUCKET>"            # senza gs://, nella regione $REGION
export REPO="lab6-repo"
```

Conviene salvarlo in `env.sh` e caricarlo con `source env.sh`. Le prove in locale
(`USE_SYNTHETIC=1`) non richiedono alcuna variabile:

```bash
cd local/
pip install -r requirements.txt
```

## Percorso consigliato

Ogni esercitazione ha una versione locale e una su GCP.

| Parte | Cosa fare | Dove |
|---|---|---|
| 1A | `train_spot.py` in locale: `kill -TERM`, poi ripresa dallo stesso batch | [1A — Locale](#1a--locale) |
| 1B | Custom Job su Spot VM in Vertex AI con checkpoint su GCS | [1B — GCP](#1b--gcp-custom-job-vertex-ai-su-spot-vm) |
| 2A | Due `torchrun` su localhost: scale up e scale down | [2A — Locale](#2a--locale-due-nodi-sulla-stessa-macchina) |
| 2B | Due Spot VM su Compute Engine: si ferma e si riavvia `node-b` | [2B — GCP](#2b--gcp-due-spot-vm-su-compute-engine) |

## Parte 1 — Fault-tolerance

### 1A — Locale

#### 1.1 Training da zero

```bash
USE_SYNTHETIC=1 N_EPOCHS=20 python train_spot.py
```

Nei log: `Nessun checkpoint trovato — training da zero`, poi un
`Checkpoint salvato (fine epoch)` per ogni epoch.

Per ripartire da zero cancella i checkpoint: `rm -rf /tmp/checkpoints/lezione6`.

#### 1.2 Simulazione della preemption

**Terminale 1** (BATCH_SLEEP rallenta il training per dare il tempo di agire):

```bash
rm -rf /tmp/checkpoints/lezione6
USE_SYNTHETIC=1 N_EPOCHS=50 BATCH_SLEEP=0.05 python train_spot.py
```

**Terminale 2**, dopo qualche epoch:

```bash
kill -TERM $(pgrep -f train_spot.py)
```

Nel Terminale 1:

```
[SIGTERM] Preavviso di terminazione ricevuto: checkpoint al termine del batch corrente
[ckpt] Checkpoint salvato (emergenza, batch 17): epoch=3, ...
[SIGTERM] Uscita all'epoch 3, batch 17/32. Il job verrà ritentato.
```

Codice di uscita: `echo $?` → `143` (128 + SIGTERM). Su Vertex AI un exit
code 0 significherebbe "job completato".

#### 1.3 Ripresa

```bash
USE_SYNTHETIC=1 N_EPOCHS=50 BATCH_SLEEP=0.05 python train_spot.py
```

Nei log: `Ripresa da epoch=3, batch=17`: stesso epoch, batch successivo.
Lo shuffle usa il seed `42 + epoch`, quindi l'ordine dei batch è lo stesso
di prima della preemption e si possono saltare quelli già fatti.

#### 1.4 Ispezione del checkpoint

```python
import torch
s = torch.load("/tmp/checkpoints/lezione6/checkpoint_latest.pt",
               map_location="cpu", weights_only=True)
print(s["epoch"], s["batch"], s["epoch_done"], s["step"], f"{s['loss']:.4f}")
```

#### 1.5 Intervallo di checkpoint

```bash
rm -rf /tmp/checkpoints/lezione6
USE_SYNTHETIC=1 N_EPOCHS=20 CHECKPOINT_INTERVAL=5 python train_spot.py
```

Prova `kill -9` invece di `kill -TERM`: senza preavviso non c'è checkpoint
di emergenza e si riparte dall'ultimo checkpoint periodico.

### 1B — GCP: Custom Job Vertex AI su Spot VM

```bash
export RUN_ID=lezione6
```

#### 1.6 Build e push (immagine usata anche in 2B)

```bash
# Una tantum: repository Docker e autenticazione
gcloud artifacts repositories create ${REPO} --repository-format=docker --location=${REGION}
gcloud auth configure-docker ${REGION}-docker.pkg.dev

cd gcp/
cp ../local/*.py .
docker build -t ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab06-spot:v1 .
docker push ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/lab06-spot:v1
```

#### 1.7 Lancio

I job Spot si inviano da gcloud/SDK (la console non li supporta).

```bash
envsubst < job_config.yaml > /tmp/job_config.yaml
gcloud ai custom-jobs create \
  --region=${REGION} --project=${PROJECT_ID} \
  --display-name=lab06-spot-checkpoint \
  --config=/tmp/job_config.yaml
```

#### 1.8 Monitoraggio

```bash
gcloud ai custom-jobs list --region=${REGION} --project=${PROJECT_ID}
gcloud ai custom-jobs describe JOB_ID --region=${REGION} --project=${PROJECT_ID}
gcloud ai custom-jobs stream-logs JOB_ID --region=${REGION} --project=${PROJECT_ID}
```

In caso di preemption il job fallisce con `STOCKOUT` e Vertex AI lo
ritenta (fino a 6 volte): nei log del nuovo tentativo compare
`Ripresa da epoch=...`.

#### 1.9 Ripresa "manuale"

Una preemption reale non si può forzare su un Custom Job. Per vedere la
ripresa da GCS: cancella il job a metà (`gcloud ai custom-jobs cancel JOB_ID ...`)
e lanciane uno nuovo con lo **stesso** `RUN_ID`: trova
`gs://${BUCKET}/checkpoints/${RUN_ID}/checkpoint_latest.pt` e riprende.

#### 1.10 Checkpoint su GCS

```bash
gsutil ls gs://${BUCKET}/checkpoints/${RUN_ID}/
gsutil cp gs://${BUCKET}/checkpoints/${RUN_ID}/checkpoint_latest.pt /tmp/
```

## Parte 2 — Elasticity

### 2A — Locale: due "nodi" sulla stessa macchina

Stesso comando in due terminali; il rendezvous `c10d` gira su `localhost:29400`.

```bash
rm -rf /tmp/checkpoints/lezione6-elastic
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1   # vedi nota sotto
USE_SYNTHETIC=1 N_EPOCHS=30 BATCH_SLEEP=0.05 \
torchrun --nnodes=1:2 --nproc-per-node=1 --max-restarts=5 \
         --rdzv-backend=c10d --rdzv-endpoint=localhost:29400 \
         --rdzv-id=lab06 train_elastic.py
```

1. **Terminale 1**: parte da solo (min = 1) → `world_size=1`. Il primo
   rendezvous attende qualche secondo altri nodi prima di partire.
2. **Terminale 2**, stesso comando, dopo che il nodo A ha iniziato le epoch → *scale up*: torchrun ferma i worker del
   nodo A, rifà il rendezvous, tutti ripartono con `world_size=2` dal
   checkpoint dell'ultima epoch completata. Il learning rate raddoppia
   (linear scaling rule) e ogni worker vede metà dei batch.
3. **Ctrl-C nel Terminale 2** → *scale down*: il worker di A perde il peer
   nella all-reduce, torchrun lo riavvia, nuovo rendezvous con un solo
   nodo, `world_size=1`.

Osserva nei log `restart #N`: un worker che fallisce consuma uno dei
`--max-restarts` (esauriti i restart, il job fallisce); un nodo che si
aggiunge fa ripartire i worker senza consumarne.

Nota: con due nodi sulla stessa macchina e PyTorch recente, lo *scale up*
può bloccarsi in un timeout del rendezvous (`DistStoreError ... MASTER_ADDR`).
`TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1` fa usare ai worker uno store separato
da quello del rendezvous ed evita il problema (verificato con PyTorch 2.15).

### 2B — GCP: due Spot VM su Compute Engine

Su Vertex AI il numero di repliche di un Custom Job è fisso: Vertex AI può
riavviare il job ma non aggiunge né toglie nodi. Per vedere l'elasticity
su GCP usiamo due Spot VM di Compute Engine, ognuna con lo stesso container
della Parte 1B che esegue `torchrun --nnodes=1:2 train_elastic.py`. Il
rendezvous gira su `lab06-node-a`, i checkpoint sono su GCS e condivisi.

Prerequisiti: immagine `lab06-spot:v1` già pushata (1.6) e rete `default`
con la regola `default-allow-internal` (traffico tra le VM).

```bash
cd gcp/
export RUN_ID=lezione6-elastic
gsutil -m rm -r gs://${BUCKET}/checkpoints/${RUN_ID}/ 2>/dev/null || true

bash elastic_vms.sh start-a     # node-a parte da solo → world_size=1
bash elastic_vms.sh logs a      # in un altro terminale: segui i log
bash elastic_vms.sh start-b     # dopo qualche epoch: scale up → world_size=2
bash elastic_vms.sh stop-b      # preemption simulata: scale down → world_size=1
bash elastic_vms.sh start-b     # node-b torna: di nuovo world_size=2
bash elastic_vms.sh delete      # alla fine elimina SEMPRE le VM
```

Fermare una Spot VM è il modo indicato da Compute Engine per simularne la
preemption. Non fermare `node-a`: ospita il rendezvous, e senza di lui i
nodi non possono ritrovarsi (in produzione il rendezvous va su un nodo
stabile o su un servizio esterno, per esempio etcd).

Checkpoint su GCS: `gsutil ls gs://${BUCKET}/checkpoints/${RUN_ID}/`.

## Domande di discussione

1. Perché l'handler di SIGTERM imposta solo un flag invece di salvare subito?
2. Perché `train_spot.py` esce con 143 e non con 0 dopo un SIGTERM?
3. Con N worker DDP, chi scrive il checkpoint? Perché serve la `barrier`?
4. In `train_elastic.py`, perché dopo un cambio di WORLD_SIZE si riparte
   dall'inizio dell'epoch e non dal batch interrotto?
5. Con `--nnodes=1:4` un nodo viene preemptato: cosa succede a rank,
   batch globale e learning rate?
6. Spot vs Standard: quante interruzioni si possono tollerare prima che il
   risparmio svanisca?
