# =============================================================================
# checkpoint.py — Logica di checkpoint per la Lezione 6
#                 (Elasticity e Fault-Tolerance)
# =============================================================================
#
# Questo modulo isola tutta la logica di salvataggio e ripristino del
# checkpoint, rendendola riusabile sia dal training single-node su Spot VM
# (train_spot.py) sia dal training elastico con torchrun (train_elastic.py).
#
# Struttura del checkpoint:
#   {
#       "epoch":      int,         epoch a cui si riferisce lo stato (0-based)
#       "batch":      int,         batch già completati in quell'epoch
#       "epoch_done": bool,        True se l'epoch è stata completata
#       "step":       int,         step globale (cumulativo tra epoch)
#       "model":      state_dict,  pesi del modello
#       "optimizer":  state_dict,  stato dell'ottimizzatore (momentum, ecc.)
#       "loss":       float,       loss media osservata fino a quel punto
#       "world_size": int,         numero di worker che hanno prodotto lo stato
#   }
#
# Due tipi di checkpoint:
#   - periodico    (epoch_done=True):  scritto a fine epoch ogni
#                  CHECKPOINT_INTERVAL epoch → si riprende dall'epoch successiva
#   - di emergenza (epoch_done=False): scritto dopo un SIGTERM, al confine
#                  di un batch → si riprende dallo stesso epoch, saltando i
#                  batch già fatti
#
# Percorsi (RUN_ID distingue i job, default "lezione6"):
#   gs://<BUCKET>/checkpoints/<RUN_ID>/checkpoint_epoch_<N>.pt
#   gs://<BUCKET>/checkpoints/<RUN_ID>/checkpoint_latest.pt   ← punto di ripresa
#   /tmp/checkpoints/<RUN_ID>/...                              ← copia locale
#
# Perché salvare anche per epoch e non solo "latest"?
#   - Rollback manuale in caso di training instabile (loss divergente)
#   - Ispezione dello stato del modello a diversi punti del training
#
# Scrittura atomica: il file locale viene scritto su un file temporaneo e poi
# rinominato con os.replace(). Se il processo muore a metà scrittura, il
# vecchio checkpoint_latest.pt resta integro. Su GCS l'upload di un oggetto
# è già atomico: o l'oggetto nuovo è visibile per intero, o resta il vecchio.
# =============================================================================

import os

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Percorsi
# ---------------------------------------------------------------------------

def _run_id() -> str:
    return os.environ.get("RUN_ID", "lezione6")


def local_ckpt_dir() -> str:
    return os.path.join("/tmp/checkpoints", _run_id())


def gcs_ckpt_prefix() -> str:
    return f"checkpoints/{_run_id()}"


# ---------------------------------------------------------------------------
# Funzioni di supporto GCS
# ---------------------------------------------------------------------------

def _gcs_upload(local_path: str, bucket_name: str, blob_name: str) -> None:
    """Carica un file locale su GCS."""
    from google.cloud import storage as gcs_storage
    client = gcs_storage.Client()
    client.bucket(bucket_name).blob(blob_name).upload_from_filename(local_path)


def _gcs_download(bucket_name: str, blob_name: str, local_path: str) -> bool:
    """
    Scarica un file da GCS. Restituisce True se il file esiste, False altrimenti.
    Non solleva eccezione se il blob non esiste (primo avvio).
    """
    from google.cloud import storage as gcs_storage
    from google.cloud.exceptions import NotFound

    client = gcs_storage.Client()
    blob = client.bucket(bucket_name).blob(blob_name)
    try:
        blob.download_to_filename(local_path)
        return True
    except NotFound:
        return False


def _atomic_save(obj, path: str) -> None:
    """torch.save su file temporaneo + rename atomico."""
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# API pubblica
# ---------------------------------------------------------------------------

def save_checkpoint(
    model:      nn.Module,
    optimizer:  torch.optim.Optimizer,
    epoch:      int,
    step:       int,
    loss:       float,
    batch:      int  = 0,
    epoch_done: bool = True,
    world_size: int  = 1,
    use_gcs:    bool = False,
    bucket:     str  = "",
) -> None:
    """
    Salva il checkpoint del modello.

    Scrive sempre checkpoint_latest.pt (il punto di ripresa). Se l'epoch è
    completata scrive anche checkpoint_epoch_<epoch>.pt (immutabile).

    Con use_gcs=True i file vengono caricati su GCS DOPO il salvataggio
    locale in /tmp (scrittura locale sempre più veloce di GCS).

    Parametri
    ----------
    model      : modello PyTorch (NON il wrapper DDP: passare model.module)
    optimizer  : ottimizzatore (necessario per ripristinare il momentum)
    epoch      : indice dell'epoch a cui si riferisce lo stato (0-based)
    step       : contatore globale degli step (cumulativo)
    loss       : loss media osservata (per logging)
    batch      : batch completati nell'epoch (rilevante se epoch_done=False)
    epoch_done : True per i checkpoint periodici di fine epoch
    world_size : numero di worker attivi al momento del salvataggio
    use_gcs    : se True, carica i checkpoint su GCS dopo il salvataggio locale
    bucket     : nome del bucket GCS (obbligatorio se use_gcs=True)
    """
    ckpt_dir = local_ckpt_dir()
    os.makedirs(ckpt_dir, exist_ok=True)

    state = {
        "epoch":      epoch,
        "batch":      batch,
        "epoch_done": epoch_done,
        "step":       step,
        "model":      model.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "loss":       loss,
        "world_size": world_size,
    }

    latest_path = os.path.join(ckpt_dir, "checkpoint_latest.pt")
    _atomic_save(state, latest_path)

    epoch_path = None
    if epoch_done:
        epoch_path = os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch}.pt")
        _atomic_save(state, epoch_path)

    kind = "fine epoch" if epoch_done else f"emergenza, batch {batch}"
    size_kb = os.path.getsize(latest_path) / 1024
    print(f"[ckpt] Checkpoint salvato ({kind}): epoch={epoch}, step={step}, "
          f"loss={loss:.4f}, size={size_kb:.1f} KB → {latest_path}")

    if use_gcs:
        if not bucket:
            raise ValueError("use_gcs=True richiede GCS_BUCKET")
        prefix = gcs_ckpt_prefix()
        if epoch_path:
            _gcs_upload(epoch_path, bucket, f"{prefix}/checkpoint_epoch_{epoch}.pt")
        # "latest" per ultimo: è l'oggetto che decide da dove si riparte
        _gcs_upload(latest_path, bucket, f"{prefix}/checkpoint_latest.pt")
        print(f"[ckpt] Caricato su gs://{bucket}/{prefix}/checkpoint_latest.pt")


def load_checkpoint(
    model:     nn.Module,
    optimizer: torch.optim.Optimizer,
    use_gcs:   bool = False,
    bucket:    str  = "",
    device:    torch.device = torch.device("cpu"),
) -> tuple[int, int, int]:
    """
    Carica il checkpoint più recente se esiste.

    Restituisce (start_epoch, start_batch, start_step):
      - checkpoint di fine epoch  → (epoch + 1, 0, step)
      - checkpoint di emergenza   → (epoch, batch, step): si riprende lo
        stesso epoch saltando i batch già processati
      - nessun checkpoint         → (0, 0, 0)

    map_location=device serve perché il checkpoint potrebbe essere stato
    salvato su un dispositivo diverso (GPU vs CPU) rispetto al nodo corrente.
    """
    ckpt_dir = local_ckpt_dir()
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_path = os.path.join(ckpt_dir, "checkpoint_latest.pt")

    if use_gcs:
        blob = f"{gcs_ckpt_prefix()}/checkpoint_latest.pt"
        found = _gcs_download(bucket, blob, latest_path)
        print(f"[ckpt] {'Scaricato' if found else 'Nessun checkpoint su'} "
              f"gs://{bucket}/{blob}")
    else:
        found = os.path.exists(latest_path)

    if not found:
        print("[ckpt] Nessun checkpoint trovato — training da zero")
        return 0, 0, 0

    # weights_only=True: il file .pt è un pickle; con weights_only=True
    # PyTorch carica solo tensori e tipi primitivi, senza eseguire codice
    # arbitrario. I nostri checkpoint contengono solo questo.
    try:
        state = torch.load(latest_path, map_location=device, weights_only=True)
    except Exception as e:
        print(f"[ckpt] Errore nel caricamento del checkpoint: {e}")
        print("[ckpt] Ripartenza da zero")
        return 0, 0, 0

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])

    if state.get("epoch_done", True):
        start_epoch, start_batch = state["epoch"] + 1, 0
    else:
        start_epoch, start_batch = state["epoch"], state["batch"]
    start_step = state["step"]

    print(f"[ckpt] Ripresa da epoch={start_epoch}, batch={start_batch}, "
          f"step={start_step} (checkpoint scritto con world_size="
          f"{state.get('world_size', 1)}, loss={state.get('loss', float('nan')):.4f})")

    return start_epoch, start_batch, start_step
