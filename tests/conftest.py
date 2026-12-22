import os
from dataclasses import dataclass

import pytest

from handbook_data import load_cases


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", help="Allow explicitly selected live tests")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-live"):
        for item in items:
            if item.get_closest_marker("live"):
                item.add_marker(pytest.mark.skip(reason="Live tests require --run-live -m live"))


@dataclass(frozen=True)
class AppConfig:
    tracking_uri: str
    experiment: str
    environment: str


@pytest.fixture(scope="session")
def app_config():
    from smoke import DEFAULT, tracking_uri

    return AppConfig(tracking_uri(), os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT,
                     os.getenv("RUN_ENVIRONMENT", "local"))


@pytest.fixture(scope="session")
def mlflow_client(app_config):
    import mlflow

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(app_config.tracking_uri)
    try:
        yield mlflow.MlflowClient(tracking_uri=app_config.tracking_uri)
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.fixture(scope="session")
def llm_client():
    from trace_handbook import offline_answer

    return offline_answer


@pytest.fixture
def chatbot(llm_client):
    from trace_handbook import HandbookChatbot

    bot = HandbookChatbot(llm_client)
    try:
        yield bot
    finally:
        bot.history.clear()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when in ("setup", "call"):
        item.run_report = report
    return report


@pytest.fixture
def mlflow_run(mlflow_client, app_config, request):
    import mlflow

    experiment = mlflow.set_experiment(app_config.experiment)
    run = mlflow.start_run(experiment_id=experiment.experiment_id,
                           run_name=request.node.name, tags={"environment": app_config.environment})
    try:
        yield run
    finally:
        report = getattr(request.node, "run_report", None)
        status = "FINISHED" if report and report.passed else "FAILED"
        if report and report.skipped:
            status = "KILLED"
        if mlflow.active_run() and mlflow.active_run().info.run_id == run.info.run_id:
            mlflow.end_run(status=status)


@pytest.fixture
def experiment_config(mlflow_client, app_config, monkeypatch, request):
    import mlflow

    name, environment = request.param
    if name is None:
        monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", name)
    monkeypatch.setenv("RUN_ENVIRONMENT", environment)
    try:
        yield name or "GenAI_Handbook_QA", environment
    finally:
        mlflow.set_experiment(app_config.experiment)


@pytest.fixture(scope="session")
def test_data():
    return load_cases()


@pytest.fixture
def evaluation_result(case, request):
    from evaluate import calibrate

    run_id, rows = calibrate([case])
    result = rows[0]
    request.node.user_properties.extend([("run_id", run_id), ("trace_id", result["trace_id"])])
    return result


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Keep ordinary pytest installs independent of the reporting group."""
    if not item.config.getoption("--alluredir", default=None):
        return
    import allure

    title = item.name.removeprefix("test_").replace("_", " ")
    allure.dynamic.title(title)
    allure.dynamic.label("pytest_id", item.nodeid)
    allure.dynamic.suite("Offline · " + item.path.stem.removeprefix("test_"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    if not item.config.getoption("--alluredir", default=None):
        return (yield)
    import allure

    title = item.name.removeprefix("test_").replace("_", " ")
    row = item.funcargs.get("evaluation_result")
    if row:
        allure.dynamic.parameter("trace_id", row["trace_id"], excluded=True)
        with allure.step(f"Expected {item.funcargs['expected']['verdict']}, actual {row['verdict']}"):
            pass
        if os.getenv("MLFLOW_UI_URL") == "http://127.0.0.1:5001" and os.getenv("HANDBOOK_OFFLINE") == "0":
            import mlflow

            run = mlflow.get_run(row["run_id"])
            allure.dynamic.link(
                f"http://127.0.0.1:5001/#/experiments/{run.info.experiment_id}/traces?selectedTraceId={row['trace_id']}",
                name="MLflow trace",
            )
    with allure.step("Check " + title):
        return (yield)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    workers = config.getoption("numprocesses", default=0)
    if not workers and not hasattr(config, "workerinput"):
        return
    if (config.getoption("markexpr") not in {"unit", "unit and not live"}
            or config.getoption("--run-live") or workers not in (None, 0, 1, 2)):
        raise pytest.UsageError("Use -n 2 -m unit for isolated tests. Run other suites serially.")
    worker = getattr(config, "workerinput", {}).get("workerid")
    if worker:
        from pathlib import Path

        root = Path(config.rootpath, "reports", "workers", config.workerinput["testrunuid"], worker).resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{root}/mlflow.db"
        os.environ["HANDBOOK_OFFLINE"] = "0"
        if config.getoption("--alluredir", default=None):
            config.option.allure_report_dir = str(Path(config.option.allure_report_dir) / worker)


def pytest_collection_finish(session):
    if not hasattr(session.config, "workerinput"):
        return
    for item in session.items:
        if (not item.get_closest_marker("unit")
                or any(item.get_closest_marker(m) for m in ("integration", "live", "evaluation"))
                or set(item.fixturenames) & {"mlflow_client", "mlflow_run", "evaluation_result"}):
            raise pytest.UsageError(f"Serial-only test selected for parallel execution: {item.nodeid}")
