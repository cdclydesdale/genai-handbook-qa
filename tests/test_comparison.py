import json
from dataclasses import replace

import pytest

from compare_prompts import run_version
from handbook import build_prompt
from trace_handbook import offline_answer


@pytest.mark.unit
def test_versions_preserve_evidence(test_data):
    for case in test_data:
        first, second = [build_prompt(**case.model_inputs(), version=v).split("\n", 1)
                         for v in ("v1", "v2")]
        assert first[0] != second[0]
        assert first[1] == second[1]
        assert json.loads(second[1]) == case.model_inputs()
    with pytest.raises(ValueError, match="version"):
        build_prompt("Question?", [], version="unknown")


@pytest.mark.integration
def test_generated_answer_replaces_bad_sample(mlflow_client, test_data, app_config):
    import mlflow

    mlflow.set_experiment(app_config.experiment)
    case = next(c for c in test_data if c.id == "TC02")
    run_id, rows = run_version("v2", [replace(case, id="probe")], run_name="comparison-test-probe")
    row = rows[0]
    assert row["answer"] == offline_answer(row["prompt"]) != case.answer
    assert row["verdict"] == "pass"
    trace = mlflow_client.get_trace(row["trace_id"])
    assert trace.info.trace_metadata["mlflow.sourceRun"] == run_id
    assert trace.info.tags["prompt_version"] == "v2"
    assert len(trace.info.assessments) == 7
