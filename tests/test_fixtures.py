import pytest

from handbook import build_prompt


@pytest.mark.unit
@pytest.mark.parametrize("passages", [[], ["Annual leave is 20 days."]], ids=["empty", "supported"])
def test_chatbot_isolation(chatbot, passages):
    assert chatbot.history == []
    prompt = build_prompt("How much annual leave?", passages)
    answer = chatbot.answer(prompt)
    assert ("20 days" in answer) == bool(passages)
    assert chatbot.history == [(prompt, answer)]


@pytest.mark.integration
def test_fixture_run(mlflow_run, mlflow_client, app_config):
    import mlflow

    assert mlflow.active_run().info.run_id == mlflow_run.info.run_id
    stored = mlflow_client.get_run(mlflow_run.info.run_id)
    assert stored.info.experiment_id == mlflow_client.get_experiment_by_name(app_config.experiment).experiment_id
    assert stored.data.tags["environment"] == app_config.environment
