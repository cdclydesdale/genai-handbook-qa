"""Regression checks for the reviewed handbook calibration examples."""
import json

import pytest

from handbook_data import DATASET, load_cases

pytestmark = pytest.mark.evaluation
METRICS = {
    "groundedness", "answer_relevance", "correctness", "completeness",
    "appropriate_abstention", "context_relevance", "context_sufficiency",
}


def pytest_generate_tests(metafunc):
    # Module scope keeps the existing prompt tests' TC01–TC08 node IDs unchanged.
    if "case" not in metafunc.fixturenames:
        return
    cases = load_cases()
    path = DATASET.with_name("expected_scores.json")
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if set(baseline) != {c.id for c in cases}:
        raise ValueError(f"{path}: case IDs must match {DATASET.name}")
    params = []
    for item in cases:
        expected = baseline[item.id]
        if set(expected["failures"]) - METRICS or expected["verdict"] not in {"pass", "fail"}:
            raise ValueError(f"{path}: invalid expectation for {item.id}")
        params.append(pytest.param(item, expected, id=f"{item.id}-{expected['name']}"))
    metafunc.parametrize("case,expected", params)


@pytest.fixture
def evaluation_result(case, request):
    from evaluate import calibrate

    run_id, rows = calibrate([case])
    result = rows[0]
    request.node.user_properties.extend([("run_id", run_id), ("trace_id", result["trace_id"])])
    return result


def test_handbook_scores(case, expected, evaluation_result):
    row = evaluation_result
    context = f"{case.id} trace={row['trace_id']}"
    if row["verdict"] == "error":
        pytest.fail(f"{context} judge error: {row['error']}")
    assert set(row["scores"]) == METRICS, context
    differences = []
    for metric, assessment in row["scores"].items():
        wanted = metric not in expected["failures"]
        actual = assessment["value"]
        if actual is not wanted:
            differences.append(f"{metric}: expected {wanted}, actual {actual}. {assessment['rationale']}")
    if row["verdict"] != expected["verdict"]:
        differences.append(f"verdict: expected {expected['verdict']}, actual {row['verdict']}")
    if not row["agrees"]:
        differences.append(f"human label: {case.human_label}, actual {row['verdict']}")
    assert not differences, context + "\n" + "\n".join(differences)
