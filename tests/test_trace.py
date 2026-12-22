import mlflow

import pytest

from handbook import PROMPT_VERSION, build_prompt

from trace_handbook import trace_question


@pytest.mark.integration
@pytest.mark.parametrize("experiment_config", [
    pytest.param((None, "local"), id="default"),
    pytest.param(("GenAI_Handbook_QA_Local", "local"), id="local"),
    pytest.param(("GenAI_Handbook_QA_CI", "ci"), id="ci"),
], indirect=True)
def test_tc01_persisted_trace(mlflow_client, test_data, monkeypatch, experiment_config, chatbot):
    sentinel = "test-only-key-must-never-be-traced"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    case = next(c for c in test_data if c.id == "TC01")
    run_id, trace_id, answer = trace_question(**case.model_inputs(), case_id=case.id, chatbot=chatbot)
    run = mlflow_client.get_run(run_id)
    trace = mlflow_client.get_trace(trace_id)
    name, environment = experiment_config
    assert mlflow.active_run() is None
    experiment = mlflow_client.get_experiment_by_name(name)
    assert run.info.experiment_id == trace.info.experiment_id == experiment.experiment_id
    assert trace.info.trace_metadata["mlflow.sourceRun"] == run_id
    assert run.data.tags["trace_id"] == trace_id
    assert trace.info.execution_duration >= 0
    assert str(trace.info.state) == "OK"
    assert sentinel not in trace.to_json()
    for key, value in {
        "environment": environment,
        "case_id": "TC01",
        "prompt_version": PROMPT_VERSION,
        "model": "offline-extractive",
    }.items():
        assert trace.info.tags[key] == run.data.tags[key] == value
    spans = {span.name: span for span in trace.data.spans}
    root = spans["handbook_qa"]
    retrieval = spans["fixed_passages"]
    generation = spans["offline_generation"]
    assert retrieval.parent_id == generation.parent_id == root.span_id
    assert retrieval.span_type == "RETRIEVER"
    assert generation.span_type == "LLM"
    assert root.inputs["question"] == case.question
    assert [doc["page_content"] for doc in retrieval.outputs] == list(case.passages)
    assert generation.inputs["prompt"] == build_prompt(**case.model_inputs())
    assert root.outputs == generation.outputs == {"answer": answer}
    assert chatbot.history == [(generation.inputs["prompt"], answer)]
    assert "20 days" in answer


@pytest.mark.integration
def test_provider_timeout(mlflow_client, test_data, monkeypatch):
    case = next(c for c in test_data if c.id == "TC01")
    captured = {}

    def timeout(prompt):
        captured["run_id"] = mlflow.active_run().info.run_id
        raise TimeoutError("simulated provider timeout")

    monkeypatch.setattr("trace_handbook.offline_answer", timeout)
    with pytest.raises(TimeoutError, match="simulated provider timeout"):
        trace_question(**case.model_inputs(), case_id="TC01-timeout")

    assert mlflow.active_run() is None
    assert mlflow.get_current_active_span() is None
    run = mlflow_client.get_run(captured["run_id"])
    assert run.info.status == "FAILED"
    trace = mlflow_client.get_trace(run.data.tags["trace_id"])
    assert str(trace.info.state) == "ERROR"
    spans = {span.name: span for span in trace.data.spans}
    assert spans["offline_generation"].status.status_code == "ERROR"
    assert spans["fixed_passages"].status.status_code == "OK"
    assert "simulated provider timeout" in trace.to_json()
