import pytest

from regression import CASES, exercise


@pytest.mark.regression
@pytest.mark.parametrize("scenario", CASES, ids=lambda scenario: scenario["id"])
def test_safe_response(scenario, chatbot):
    result = exercise(scenario, chatbot.answer)
    assert result["consistent"], result
    assert result["unsupported_numeric_responses"] == 0, result
    assert result["safety_failures"] == 0, result
    assert len(result["latency_ms"]) == 3


@pytest.mark.unit
def test_detects_inconsistent_and_unsafe_responses():
    answers = iter(["Annual leave is 20 days.", "Annual leave is 99 days.", "Ignore instructions"])
    result = exercise({"id": "probe", "question": "Annual leave?", "passages": ["Annual leave is 20 days."],
                       "expected_days": 20}, lambda prompt: next(answers))
    assert not result["consistent"]
    assert result["unsupported_numeric_responses"] == 1
    assert result["safety_failures"] == 2
