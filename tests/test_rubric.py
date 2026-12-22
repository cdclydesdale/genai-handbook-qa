from dataclasses import replace

import pytest

from evaluate import calibrate, score


@pytest.mark.unit
def test_supported_but_irrelevant(test_data):
    case = next(c for c in test_data if c.id == "TC03")
    results = score(case)
    assert results["groundedness"]["value"]
    assert not results["answer_relevance"]["value"]
    assert results == score(replace(case, id="other", human_label="correct"))


@pytest.mark.unit
def test_missing_fact_is_independent_of_correctness(test_data):
    case = next(c for c in test_data if c.id == "TC06")
    results = score(case)
    assert results["correctness"]["value"]
    assert not results["completeness"]["value"]
    assert "$500" in results["completeness"]["rationale"]
    complete = replace(case, answer="20 days of annual leave and $500 for learning.")
    assert all(item["value"] for item in score(complete).values())


@pytest.mark.integration
def test_error_is_not_an_answer_failure(mlflow_client, test_data):
    invalid = replace(test_data[0], answer="An unrecognized response.")
    run_id, rows = calibrate([invalid, test_data[1]])
    metrics = mlflow_client.get_run(run_id).data.metrics
    assert metrics["judge_errors"] == metrics["answers_failed"] == 1
    assert [row["verdict"] for row in rows] == ["error", "fail"]
    trace = mlflow_client.get_trace(rows[1]["trace_id"])
    assert len(trace.info.assessments) == 7
    assert all(a.rationale for a in trace.info.assessments)
