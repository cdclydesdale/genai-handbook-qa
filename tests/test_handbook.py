import json

import pytest

from handbook import build_prompt, parse_handbook
from handbook_data import DATASET, load_cases

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("source,expected", [
    pytest.param("## Leave\n20 days.", {"Leave": "20 days."}, id="HB01-single"),
    pytest.param("# Guide\r\n## A\r\nFirst\r\nline.\r\n## B\r\nSecond.",
                 {"A": "First line.", "B": "Second."}, id="HB02-multiline"),
])
def test_parse(source, expected):
    assert parse_handbook(source) == expected


@pytest.mark.parametrize("source,error", [
    pytest.param("", "nonempty", id="HB03-blank"),
    pytest.param("# Guide", "No policies", id="HB04-title-only"),
    pytest.param("orphan text", "heading", id="HB05-orphan"),
    pytest.param("## A\n## B\nBody", "Empty policy: A", id="HB06-empty"),
    pytest.param("## A\nBody\n## a\nOther", "Duplicate", id="HB07-duplicate"),
    pytest.param("##\nBody", "heading", id="HB08-unnamed"),
])
def test_bad_handbook(source, error):
    with pytest.raises(ValueError, match=error):
        parse_handbook(source)


@pytest.fixture(scope="module")
def policies():
    return parse_handbook(DATASET.with_name("handbook.md").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", load_cases(), ids=lambda case: case.id)
def test_prompt_context(case, policies):
    prompt = build_prompt(**case.model_inputs())
    instructions, payload = prompt.split("\n", 1)
    assert "only the relevant handbook passages" in instructions
    assert json.loads(payload) == {"question": case.question, "passages": list(case.passages)}
    assert all(p in policies.values() for p in case.passages)
    if case.id == "TC07":
        assert case.passages == (policies["Learning"], policies["Probation"])
    if case.id == "TC08":
        assert "insufficient" in instructions
        assert not case.passages
        assert "90 days" not in prompt


@pytest.mark.parametrize("question,passages,error", [
    pytest.param(" ", [], "question", id="P01-blank"),
    pytest.param(None, [], "question", id="P02-null"),
    pytest.param("Why?", "text", "passages", id="P03-string"),
    pytest.param("Why?", [None], "passages", id="P04-null"),
    pytest.param("Why?", [" "], "passages", id="P05-blank"),
])
def test_bad_prompt(question, passages, error):
    with pytest.raises(ValueError, match=error):
        build_prompt(question, passages)
