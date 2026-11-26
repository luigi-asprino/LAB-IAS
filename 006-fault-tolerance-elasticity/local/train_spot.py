# =============================================================================
# train_spot.py — Fault-tolerance: training su Spot VM con SIGTERM handler
#                 e checkpoint automatico (Lezione 6)
# =============================================================================
#
# Pattern implementato:
#   1. All'avvio cerca un checkpoint (GCS o locale) e riprende dal punto
#      salvato: inizio dell'epoch successiva (checkpoint periodico) oppure
#      stesso epoch, batch successivo (checkpoint di emergenza).
#   2. Ogni CHECKPOINT_INTERVAL epoch salva un checkpoint periodico.
#   3. Alla ricezione di SIGTERM (preavviso di preemption) l'handler imposta
#      SOLO un flag. Il loop lo controlla a fine batch: lì lo stato è
#      coerente (pesi e optimizer aggiornati insieme), salva un checkpoint di
#      emergenza ed esce con codice 143 (128 + SIGTERM).
#
# Perché non salvare direttamente dentro l'handler?
#   L'handler Python viene eseguito tra due istruzioni bytecode del thread
#   principale, anche a metà di optimizer.step(): salvare lì può catturare
#   uno stato incoerente. Il flag sposta il salvataggio in un punto sicuro.
#
# Perché uscire con 143 e non con 0?
#   Su Vertex AI un exit code 0 della replica primaria significa "job
#   completato con successo": uscire con 0 dopo un SIGTERM dichiarerebbe
#   concluso un training a metà.
#
# Lancio locale (simulazione preemption):
#   # Terminale 1
#   USE_SYNTHETIC=1 N_EPOCHS=50 BATCH_SLEEP=0.05 python train_spot.py
#   # Terminale 2, dopo qualche epoch
#   kill -TERM $(pgrep -f train_spot.py)
#   # Riavvio: riprende dallo stesso epoch, batch successivo
#   USE_SYNTHETIC=1 N_EPOCHS=50 BATCH_SLEEP=0.05 python train_spot.py
#
# Variabili d'ambiente:
#   USE_SYNTHETIC        "1" (default) = dataset sintetico | "0" = GCS
#   N_SAMPLES, N_FEATURES dimensioni del dataset sintetico
#   BATCH_SIZE           campioni per batch (default 128)
#   N_EPOCHS             numero totale di epoch (default 20)
#   LR                   learning rate SGD (default 0.05)
#   CHECKPOINT_INTERVAL  ogni quante epoch salvare (default 1)
#   BATCH_SLEEP          pausa in secondi dopo ogni batch, per rallentare
#                        la demo locale (default 0)
#   RUN_ID               nome del run, usato nel percorso dei checkpoint
#   CKPT_TO_GCS          "1" = checkpoint su GCS (default: "1" se USE_SYNTHETIC=0)
#   GCS_BUCKET           bucket GCS (obbligatorio per dati o checkpoint su GCS)
#   GCS_MODEL_PATH       percorso GCS del modello finale (default models/<RUN_ID>/)
# =============================================================================

import os
import signal
import sys
import time

import torch
import torch.nn as nn

from checkpoint import save_checkpoint, load_checkpoint
from dataset import build_dataloader
from model import MLP

SEED = 42


# =============================================================================
# SEZIONE 1 — Configurazione
# =============================================================================

def get_config() -> dict:
    synthetic = os.environ.get("USE_SYNTHETIC", "1") == "1"
    # Checkpoint su GCS: di default solo se anche i dati vengono da GCS;
    # CKPT_TO_GCS=1 li forza su GCS anche con il dataset sintetico.
    use_gcs = os.environ.get("CKPT_TO_GCS", "0" if synthetic else "1") == "1"
    bucket  = os.environ.get("GCS_BUCKET", "")
    if (use_gcs or not synthetic) and not bucket:
        sys.exit("[init] GCS_BUCKET obbligatorio con USE_SYNTHETIC=0 o CKPT_TO_GCS=1")
    run_id = os.environ.get("RUN_ID", "lezione6")

    return {
        "batch_size":           int(os.environ.get("BATCH_SIZE",           "128")),
        "n_epochs":             int(os.environ.get("N_EPOCHS",             "20")),
        "lr":                 float(os.environ.get("LR",                   "0.05")),
        "checkpoint_interval":  int(os.environ.get("CHECKPOINT_INTERVAL",  "1")),
        "batch_sleep":        float(os.environ.get("BATCH_SLEEP",          "0")),
        "use_gcs":              use_gcs,
        "bucket":               bucket,
        "model_path":           os.environ.get("GCS_MODEL_PATH", f"models/{run_id}/"),
    }


# =============================================================================
# SEZIONE 2 — SIGTERM handler: imposta solo un flag
# =============================================================================

_stop_requested = False


def _sigterm_handler(signum, frame):
    global _stop_requested
    _stop_requested = True
    print("\n[SIGTERM] Preavviso di terminazione ricevuto: "
          "checkpoint al termine del batch corrente")


# =============================================================================
# SEZIONE 3 — Salvataggio del modello finale
# =============================================================================

def _save_final_model(model: MLP, cfg: dict) -> None:
    """Salva i soli pesi a fine training (senza stato dell'ottimizzatore)."""
    if not cfg["use_gcs"]:
        path = "/tmp/model_lezione6.pth"
        torch.save(model.state_dict(), path)
        print(f"[save] Modello finale salvato in {path}")
        return

    import io
    from google.cloud import storage as gcs_storage

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    blob_name = f"{cfg['model_path']}model_final.pth"
    gcs_storage.Client().bucket(cfg["bucket"]).blob(blob_name).upload_from_file(
        buf, content_type="application/octet-stream"
    )
    print(f"[save] Modello finale salvato su gs://{cfg['bucket']}/{blob_name}")


# =============================================================================
# SEZIONE 4 — Loop di training
# =============================================================================

def train():
    cfg    = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={device}  n_epochs={cfg['n_epochs']}  use_gcs={cfg['use_gcs']}")

    # Registriamo l'handler subito: anche un SIGTERM durante il caricamento
    # dei dati viene ricordato e gestito al primo punto sicuro.
    signal.signal(signal.SIGTERM, _sigterm_handler)

    # ── Dati: shuffle riproducibile (seed + epoch) ───────────────────────────
    gen = torch.Generator()
    loader, dataset = build_dataloader(batch_size=cfg["batch_size"],
                                       generator=gen, seed=SEED)
    n_batches_per_epoch = len(loader)
    print(f"[data] {len(dataset)} campioni | {n_batches_per_epoch} batch per epoch")

    # ── Modello e ottimizzatore ──────────────────────────────────────────────
    model     = MLP(in_features=dataset.n_features, n_classes=dataset.n_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    print(f"[model] {model.param_count():,} parametri | "
          f"checkpoint ~{model.param_bytes() / 1024:.1f} KB")

    # ── Ripresa ──────────────────────────────────────────────────────────────
    start_epoch, start_batch, global_step = load_checkpoint(
        model, optimizer, use_gcs=cfg["use_gcs"], bucket=cfg["bucket"], device=device,
    )
    if start_epoch >= cfg["n_epochs"]:
        print("[init] Training già completato.")
        return

    ckpt_args = dict(use_gcs=cfg["use_gcs"], bucket=cfg["bucket"])

    for epoch in range(start_epoch, cfg["n_epochs"]):
        model.train()
        gen.manual_seed(SEED + epoch)          # stesso ordine dei batch a ogni ripresa
        skip = start_batch if epoch == start_epoch else 0
        total_loss, n_done = 0.0, 0
        t0 = time.perf_counter()

        for i, (X, y) in enumerate(loader):
            if i < skip:                       # batch già fatti prima della preemption
                continue

            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

            total_loss  += loss.item()
            n_done      += 1
            global_step += 1
            if cfg["batch_sleep"]:
                time.sleep(cfg["batch_sleep"])

            # ── Punto sicuro: fine batch ─────────────────────────────────────
            if _stop_requested:
                save_checkpoint(model, optimizer, epoch=epoch, step=global_step,
                                loss=total_loss / n_done, batch=i + 1,
                                epoch_done=False, **ckpt_args)
                print(f"[SIGTERM] Uscita all'epoch {epoch}, batch {i + 1}/"
                      f"{n_batches_per_epoch}. Il job verrà ritentato.")
                sys.exit(128 + signal.SIGTERM)

        avg_loss = total_loss / max(n_done, 1)
        print(f"Epoch {epoch+1:>3}/{cfg['n_epochs']} | loss={avg_loss:.4f} | "
              f"step={global_step:>6} | tempo={time.perf_counter() - t0:.2f}s")

        # ── Checkpoint periodico ─────────────────────────────────────────────
        if (epoch + 1) % cfg["checkpoint_interval"] == 0:
            save_checkpoint(model, optimizer, epoch=epoch, step=global_step,
                            loss=avg_loss, epoch_done=True, **ckpt_args)

    _save_final_model(model, cfg)
    print("[done] Training completato")


if __name__ == "__main__":
    train()
