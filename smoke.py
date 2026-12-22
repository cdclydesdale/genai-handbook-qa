"""Check MLflow tracking without calling an LLM."""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient

DEFAULT = "GenAI_Handbook_QA"
TAGS = {"environment": os.getenv("RUN_ENVIRONMENT", "local"), "model": "fixture", "prompt_version": "v1"}


def tracking_uri():
    root = Path(".local").resolve()
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if os.getenv("HANDBOOK_OFFLINE") == "1":
        root.mkdir(exist_ok=True)
        uri = f"sqlite:///{root}/mlflow.db"
        return uri
    return uri or "http://127.0.0.1:5001"


def settings():
    mlflow.set_tracking_uri(tracking_uri())
    return MlflowClient(), os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT


def verify(run_id):
    client, name = settings()
    run = client.get_run(run_id)
    experiment = client.get_experiment_by_name(name)
    if not experiment or run.info.experiment_id != experiment.experiment_id:
        raise ValueError("Unexpected experiment")
    if run.info.status != "FINISHED" or any(
        run.data.tags.get(k) != v for k, v in TAGS.items()
    ):
        raise ValueError("Unexpected run status or tags")
    with TemporaryDirectory() as folder:
        path = client.download_artifacts(run_id, "result.json", folder)
        if json.loads(Path(path).read_text()) != {"status": "ok"}:
            raise ValueError("Artifact mismatch")
    return run_id


def smoke():
    _, name = settings()
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name="local-smoke", tags=TAGS) as run:
        mlflow.log_dict({"status": "ok"}, "result.json")
    return verify(run.info.run_id)


if __name__ == "__main__":
    print(verify(sys.argv[1]) if len(sys.argv) > 1 else smoke())
