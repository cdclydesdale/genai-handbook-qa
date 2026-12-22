import pytest
from handbook_data import load_cases


@pytest.fixture(scope="session")
def mlflow_client():
    from smoke import settings
    client, _ = settings()
    return client


@pytest.fixture
def experiment_config(mlflow_client, monkeypatch, request):
    import os
    import mlflow
    from smoke import DEFAULT

    original = os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT
    name, environment = request.param
    if name is None:
        monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", name)
    monkeypatch.setenv("RUN_ENVIRONMENT", environment)
    try:
        yield name or "GenAI_Handbook_QA", environment
    finally:
        mlflow.set_experiment(original)


@pytest.fixture(scope="session")
def test_data():
    return load_cases()
