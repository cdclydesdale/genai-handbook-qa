import pytest
from smoke import smoke


@pytest.mark.integration
def test_run_and_artifact(mlflow_client):
    run_id = smoke()
    assert mlflow_client.get_run(run_id).info.run_name == "local-smoke"


@pytest.mark.unit
def test_tracking_destinations(monkeypatch, tmp_path):
    from smoke import tracking_uri

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("HANDBOOK_OFFLINE", raising=False)
    assert tracking_uri() == "http://127.0.0.1:5001"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert tracking_uri() == "http://mlflow:5000"
    monkeypatch.setenv("HANDBOOK_OFFLINE", "1")
    assert tracking_uri() == f"sqlite:///{tmp_path.resolve()}/.local/mlflow.db"
