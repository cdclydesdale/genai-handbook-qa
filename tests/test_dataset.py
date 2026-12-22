import json
from pathlib import Path

import pytest

from handbook_data import DATASET, load_cases

pytestmark = pytest.mark.unit


def test_handbook_cases(test_data):
    assert [c.id for c in test_data] == [f"TC{i:02}" for i in range(1, 9)]
    assert [c.human_label for c in test_data] == [
        "correct", "unsupported", "irrelevant", "invented_policy",
        "appropriate_abstention", "incomplete", "correct", "appropriate_abstention",
    ]
    handbook = DATASET.with_name("handbook.md").read_text().splitlines()
    for case in test_data:
        assert all(s in handbook for s in case.passages + case.facts), case.id
        assert set(case.model_inputs()) == {"question", "passages"}
    distractor, missing = test_data[-2:]
    assert distractor.question == missing.question
    assert set(distractor.passages) - set(distractor.facts)
    assert missing.facts == distractor.facts
    assert not missing.passages and missing.behavior == "abstain"


def test_one_read_and_isolated_inputs(tmp_path, monkeypatch):
    path = tmp_path / "cases.json"
    path.write_bytes(DATASET.read_bytes())
    original = Path.read_text
    reads = []

    def observe(file, **kwargs):
        reads.append(file)
        return original(file, **kwargs)

    monkeypatch.setattr(Path, "read_text", observe)
    load_cases(path)[0].model_inputs()["passages"].clear()
    assert load_cases(path)[0].passages
    assert reads == [path]


@pytest.mark.parametrize("raw,detail", [
    ("[{", "line 1 column 3"), ("[]", "nonempty list"), ("{}", "nonempty list"),
])
def test_invalid_document(tmp_path, raw, detail):
    path = tmp_path / "bad.json"
    path.write_text(raw)
    with pytest.raises(ValueError, match=detail) as error:
        load_cases(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("change,detail", [
    (lambda rows: rows.append(rows[0]), "duplicate ID TC01"),
    (lambda rows: rows[0].update(id=" "), "invalid id"),
    (lambda rows: rows[0]["inputs"].pop("question"), "missing question"),
    (lambda rows: rows[0]["inputs"].update(question=42), "invalid question"),
    (lambda rows: rows[0]["inputs"].update(passages=[]), "requires passages"),
    (lambda rows: rows[0]["inputs"].update(passages=[None]), "invalid passages"),
    (lambda rows: rows[0]["expected"].update(facts="20"), "invalid facts"),
    (lambda rows: rows[0]["expected"].update(behavior="guess"), "invalid behavior"),
    (lambda rows: rows[0]["sample"].update(answer=False), "invalid answer"),
    (lambda rows: rows[0]["sample"].update(human_label=""), "invalid human_label"),
])
def test_invalid_case(tmp_path, change, detail):
    rows = json.loads(DATASET.read_text())[:1]
    change(rows)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match=detail) as error:
        load_cases(path)
    assert f"{path}[" in str(error.value)
