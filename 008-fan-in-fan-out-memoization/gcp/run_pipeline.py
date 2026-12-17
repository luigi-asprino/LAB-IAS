"""
Sottomette la pipeline di ../local/pipeline.py a Vertex AI Pipelines.
Configurazione dalle variabili d'ambiente: PROJECT_ID, REGION, BUCKET.

    python run_pipeline.py
    python run_pipeline.py                              # step tutti "cached"
    python run_pipeline.py --lrs 0.001 0.01 0.1 0.3     # ricalcola il necessario
    python run_pipeline.py --no-cache
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["KFP_TARGET"] = "vertex"  # prima di importare la pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "local"))

from google.cloud import aiplatform  # noqa: E402
from kfp import compiler  # noqa: E402

from pipeline import training_pipeline  # noqa: E402


def env(name, default=None):
    value = os.environ.get(name, default)
    if not value:
        sys.exit(f"ERRORE: variabile d'ambiente {name} non impostata (vedi README)")
    return value


p = argparse.ArgumentParser()
p.add_argument("--lrs", nargs="+", type=float, default=[0.001, 0.01, 0.1])
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--data-version", default="v1")
p.add_argument("--no-cache", action="store_true")
a = p.parse_args()

project, region = env("PROJECT_ID"), env("REGION", "europe-west4")
bucket = env("BUCKET").removeprefix("gs://").strip("/")

compiler.Compiler().compile(training_pipeline, "pipeline.yaml")
aiplatform.init(project=project, location=region)
job = aiplatform.PipelineJob(
    display_name="lab8-fan-out-fan-in",
    template_path="pipeline.yaml",
    pipeline_root=f"gs://{bucket}/lab8/pipeline-root",
    parameter_values={
        "learning_rates": a.lrs,
        "epochs": a.epochs,
        "data_version": a.data_version,
    },
    enable_caching=not a.no_cache,
)
job.run()  # stampa il link alla console e attende la fine
