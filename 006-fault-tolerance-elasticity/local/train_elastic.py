# =============================================================================
# train_elastic.py — Elasticity: training DDP con torchrun elastico
#                    (Lezione 6)
# =============================================================================
#
# torchrun (TorchElastic) tratta guasti e cambi di scala allo stesso modo:
# ogni volta che un nodo esce o entra nel job ("membership change"),
# l'agente di torchrun ferma TUTTI i worker, rifà il rendezvous e li
# riavvia con nuovi RANK e WORLD_SIZE. Un worker fallito consuma uno dei
# --max-restarts; un nodo che si aggiunge no.
#
# Lo script quindi deve essere scritto come se potesse ripartire in
# qualsiasi momento, con un numero diverso di worker:
#   1. legge il checkpoint all'avvio (tutti i rank)
#   2. ricostruisce DistributedSampler con il WORLD_SIZE corrente
#   3. adatta il learning rate al batch globale (linear scaling rule)
#   4. salva il checkpoint a fine epoch (solo rank 0) + barrier
#
# Granularità: qui il checkpoint è per epoch, quindi un membership change
# fa ripetere l'epoch in corso. Con WORLD_SIZE diverso lo sharding dei dati
# cambia, e riprendere "a metà epoch" richiederebbe di rimappare gli indici:
# ripartire dall'inizio dell'epoch è la scelta più semplice e corretta.
#
# ── Demo locale: due "nodi" sulla stessa macchina ─────────────────────────────
#   Terminale 1 (nodo A):
#     export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1   # vedi README
#     USE_SYNTHETIC=1 N_EPOCHS=30 BATCH_SLEEP=0.05 \
#     torchrun --nnodes=1:2 --nproc-per-node=1 --max-restarts=5 \
#              --rdzv-backend=c10d --rdzv-endpoint=localhost:29400 \
#              --rdzv-id=lab06 train_elastic.py
#     → parte da solo (min=1): world_size=1
#
#   Terminale 2 (nodo B), stesso comando, dopo che A ha iniziato le epoch:
#     → scale up: A ferma i worker, nuovo rendezvous, world_size=2
#
#   Ctrl-C nel Terminale 2:
#     → scale down: il worker di A perde il peer, torchrun lo riavvia,
#       nuovo rendezvous con un solo nodo, world_size=1
#
# Variabili d'ambiente: come train_spot.py (BATCH_SIZE è per worker).
# RUN_ID di default: lezione6-elastic.
# =============================================================================

import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

os.environ.setdefault("RUN_ID", "lezione6-elastic")

from checkpoint import save_checkpoint, load_checkpoint   # noqa: E402
from dataset import build_dataset, build_dataloader       # noqa: E402
from model import MLP                                     # noqa: E402

SEED = 42


def log(msg: str) -> None:
    print(f"[rank {dist.get_rank()}/{dist.get_world_size()}] {msg}", flush=True)


def train():
    # torchrun imposta RANK, WORLD_SIZE, MASTER_ADDR/PORT e
    # TORCHELASTIC_RESTART_COUNT; init_process_group li legge dall'ambiente.
    # Timeout breve: se un peer sparisce, la collective fallisce in fretta
    # e torchrun può avviare il nuovo rendezvous.
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    restarts = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))

    batch_size  = int(os.environ.get("BATCH_SIZE", "64"))      # per worker
    n_epochs    = int(os.environ.get("N_EPOCHS", "20"))
    base_lr     = float(os.environ.get("LR", "0.05"))           # per 1 worker
    batch_sleep = float(os.environ.get("BATCH_SLEEP", "0"))
    synthetic   = os.environ.get("USE_SYNTHETIC", "1") == "1"
    use_gcs     = os.environ.get("CKPT_TO_GCS", "0" if synthetic else "1") == "1"
    bucket      = os.environ.get("GCS_BUCKET", "")

    log(f"avvio: restart #{restarts}, world_size={world_size}, "
        f"batch globale={batch_size * world_size}")

    # ── Dati: lo sharding dipende dal WORLD_SIZE corrente ────────────────────
    dataset = build_dataset(seed=SEED)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=SEED)
    loader, _ = build_dataloader(batch_size=batch_size, sampler=sampler, seed=SEED)

    # ── Modello, ottimizzatore, ripresa ──────────────────────────────────────
    model     = MLP(in_features=dataset.n_features, n_classes=dataset.n_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=base_lr, momentum=0.9)
    start_epoch, _, global_step = load_checkpoint(model, optimizer,
                                                  use_gcs=use_gcs, bucket=bucket)

    # Linear scaling rule: il batch globale è proporzionale a world_size,
    # quindi anche il learning rate (va reimpostato DOPO il load, perché
    # lo state_dict dell'ottimizzatore contiene il vecchio lr).
    lr = base_lr * world_size
    for group in optimizer.param_groups:
        group["lr"] = lr
    log(f"lr={lr:.3f}, riprendo da epoch {start_epoch}")

    ddp_model = DDP(model)        # DDP sincronizza i pesi dal rank 0 all'avvio
    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, n_epochs):
        sampler.set_epoch(epoch)
        ddp_model.train()
        total_loss, n_batches, t0 = 0.0, 0, time.perf_counter()

        for X, y in loader:
            optimizer.zero_grad()
            loss = criterion(ddp_model(X), y)
            loss.backward()                    # all-reduce dei gradienti
            optimizer.step()
            total_loss  += loss.item()
            n_batches   += 1
            global_step += 1
            if batch_sleep:
                time.sleep(batch_sleep)

        avg_loss = total_loss / max(n_batches, 1)
        log(f"epoch {epoch + 1}/{n_epochs} loss={avg_loss:.4f} "
            f"batch/worker={n_batches} tempo={time.perf_counter() - t0:.1f}s")

        # Solo rank 0 scrive (evita N scritture concorrenti sullo stesso file);
        # la barrier garantisce che nessun rank inizi l'epoch successiva
        # prima che il checkpoint sia stato scritto.
        if rank == 0:
            save_checkpoint(model, optimizer, epoch=epoch, step=global_step,
                            loss=avg_loss, epoch_done=True, world_size=world_size,
                            use_gcs=use_gcs, bucket=bucket)
        dist.barrier()

    if rank == 0:
        log("training completato")
    dist.destroy_process_group()


if __name__ == "__main__":
    train()
