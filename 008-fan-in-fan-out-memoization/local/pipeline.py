"""
Parte 1 e 2: fan-out / fan-in e step memoization con Kubeflow Pipelines.

    preprocess                    eseguito una volta
        |
    ParallelFor(learning_rates)   FAN-OUT: un training per ogni valore
        |
    select_best                   FAN-IN: raccoglie le metriche e sceglie

La cache degli step e' attiva: rieseguendo la pipeline, KFP salta gli step il
cui codice e i cui input non sono cambiati.

    python pipeline.py                        # prima esecuzione
    python pipeline.py                        # tutto dalla cache
    python pipeline.py --lrs 0.001 0.01 0.1 0.3
    python pipeline.py --no-cache

La stessa definizione viene sottomessa a Vertex AI da ../gcp/run_pipeline.py.
"""

import argparse
import os
from typing import List

from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

# In locale i componenti usano il Python corrente (torch e' gia' installato).
# Su Vertex AI ogni componente gira in un container python:3.11-slim, che deve
# installare torch: run_pipeline.py imposta KFP_TARGET prima di importare.
ON_VERTEX = os.environ.get("KFP_TARGET") == "vertex"
TORCH = dict(
    base_image="python:3.11-slim",
    packages_to_install=["torch"] if ON_VERTEX else None,
    pip_index_urls=(
        ["https://download.pytorch.org/whl/cpu", "https://pypi.org/simple"]
        if ON_VERTEX else None
    ),
)


@dsl.component(**TORCH)
def preprocess(n_samples: int, data_version: str, dataset: Output[Dataset]):
    """Genera un dataset sintetico, lo stesso per tutti i branch."""
    import time
    import torch

    time.sleep(3)  # simula un preprocessing costoso
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n_samples, 20, generator=g)
    y = (x[:, :3].sum(dim=1) > 0).long()
    torch.save({"x": x, "y": y}, dataset.path)
    print(f"[preprocess] {n_samples} campioni, versione {data_version}")


@dsl.component(**TORCH)
def train(
    dataset: Input[Dataset],
    lr: float,
    epochs: int,
    model: Output[Model],
    metrics: Output[Metrics],
):
    """Un branch del fan-out: allena un MLP con un dato learning rate."""
    import json
    import time
    import torch

    time.sleep(3)  # simula un training costoso
    torch.manual_seed(0)
    data = torch.load(dataset.path)
    x, y = data["x"], data["y"]
    n = int(0.8 * len(x))

    net = torch.nn.Sequential(
        torch.nn.Linear(20, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2)
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(net(x[:n]), y[:n])
        loss.backward()
        opt.step()

    with torch.no_grad():
        accuracy = (net(x[n:]).argmax(dim=1) == y[n:]).float().mean().item()

    torch.save(net.state_dict(), model.path)
    metrics.log_metric("lr", lr)
    metrics.log_metric("accuracy", accuracy)
    # La cache locale di KFP considera valido un risultato solo se i file dei
    # suoi artefatti esistono: log_metric da solo non crea alcun file.
    with open(metrics.path, "w") as f:
        json.dump(metrics.metadata, f)
    print(f"[train lr={lr}] accuracy di validazione = {accuracy:.4f}")


@dsl.component(base_image="python:3.11-slim")
def select_best(all_metrics: Input[List[Metrics]], report: Output[Dataset]):
    """Fan-in: parte solo quando tutti i branch hanno finito."""
    import json

    runs = [
        {"lr": m.metadata["lr"], "accuracy": m.metadata["accuracy"]}
        for m in all_metrics
    ]
    best = max(runs, key=lambda r: r["accuracy"])
    with open(report.path, "w") as f:
        json.dump({"runs": runs, "best": best}, f, indent=2)
    print(f"[select_best] {len(runs)} run, migliore: {best}")


@dsl.pipeline(name="lab8-fan-out-fan-in")
def training_pipeline(
    learning_rates: List[float] = [0.001, 0.01, 0.1],
    epochs: int = 20,
    n_samples: int = 2000,
    data_version: str = "v1",
):
    data = preprocess(n_samples=n_samples, data_version=data_version)

    with dsl.ParallelFor(learning_rates, parallelism=4) as lr:  # FAN-OUT
        run = train(dataset=data.outputs["dataset"], lr=lr, epochs=epochs)

    select_best(all_metrics=dsl.Collected(run.outputs["metrics"]))  # FAN-IN


if __name__ == "__main__":
    import time
    import kfp.local

    p = argparse.ArgumentParser()
    p.add_argument("--lrs", nargs="+", type=float, default=[0.001, 0.01, 0.1])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--data-version", default="v1")
    p.add_argument("--no-cache", action="store_true")
    a = p.parse_args()

    kfp.local.init(
        runner=kfp.local.SubprocessRunner(use_venv=False),
        pipeline_root="./local_outputs",
        enable_caching=not a.no_cache,
    )
    t0 = time.time()
    training_pipeline(
        learning_rates=a.lrs, epochs=a.epochs, data_version=a.data_version
    )
    print(f"\nTempo totale: {time.time() - t0:.1f}s")
