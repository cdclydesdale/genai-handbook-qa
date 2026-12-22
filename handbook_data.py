"""Read and validate the fixed evidence once per Python process."""
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATASET = Path(__file__).parent / "datasets" / "test_cases.json"


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    passages: tuple[str, ...]
    facts: tuple[str, ...]
    behavior: str
    answer: str
    human_label: str

    def model_inputs(self):
        return {"question": self.question, "passages": list(self.passages)}


def _parse(row, location):
    def field(obj, key, kind=str):
        if not isinstance(obj, dict) or key not in obj:
            raise ValueError(f"{location}: missing {key}")
        value = obj[key]
        if not isinstance(value, kind) or (kind is str and not value.strip()):
            raise ValueError(f"{location}: invalid {key}, expected {kind.__name__}")
        return value

    def strings(obj, key):
        values = field(obj, key, list)
        for index, item in enumerate(values):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"{location}: invalid {key}[{index}]")
        return tuple(values)

    case_id = field(row, "id").strip()
    location += f" ({case_id})"
    inputs = field(row, "inputs", dict)
    expected = field(row, "expected", dict)
    sample = field(row, "sample", dict)
    passages = strings(inputs, "passages")
    facts = strings(expected, "facts")
    behavior = field(expected, "behavior")
    if behavior not in ("answer", "abstain"):
        raise ValueError(f"{location}: invalid behavior")
    if behavior == "answer" and (not passages or not facts):
        raise ValueError(f"{location}: answering requires passages and facts")
    return Case(case_id, field(inputs, "question"), passages, facts, behavior,
                field(sample, "answer"), field(sample, "human_label"))


@cache
def load_cases(path: Path = DATASET) -> tuple[Case, ...]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty list")
    cases = {}
    for index, row in enumerate(rows):
        case = _parse(row, f"{path}[{index}]")
        if case.id in cases:
            raise ValueError(f"{path}[{index}]: duplicate ID {case.id}")
        cases[case.id] = case
    return tuple(cases.values())
