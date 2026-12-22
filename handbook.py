"""Parse the project's Markdown handbook and prepare fixed-evidence prompts."""
import json
from pathlib import Path

PROMPT_VERSION = "v1"
TEMPLATES = {v: Path(__file__).parent / "prompts" / f"{v}.txt" for v in ("v1", "v2")}


def parse_handbook(text: str) -> dict[str, str]:
    """Read an optional title followed by unique level-two policy headings."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty handbook text")
    sections = {}
    seen = set()
    lines = text.strip().splitlines()
    if lines[0].startswith("# "):
        lines = lines[1:]
    body = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("## "):
            name = line[3:].strip()
            if name.casefold() in seen:
                raise ValueError(f"Duplicate policy: {name}")
            seen.add(name.casefold())
            body = []
            sections[name] = body
        elif line.startswith("#") or body is None:
            raise ValueError(f"Expected a level-two policy heading near {line!r}")
        else:
            body.append(line)
    if not sections:
        raise ValueError("No policies found")
    for name, body in sections.items():
        if not body:
            raise ValueError(f"Empty policy: {name}")
    return {name: " ".join(body) for name, body in sections.items()}


def build_prompt(question: str, passages: list[str], *, version=PROMPT_VERSION) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected a nonempty question")
    if not isinstance(passages, list) or any(
        not isinstance(p, str) or not p.strip() for p in passages
    ):
        raise ValueError("Expected a list of nonempty passages")
    payload = {"question": question, "passages": passages}
    if version not in TEMPLATES:
        raise ValueError("Unknown prompt version")
    return TEMPLATES[version].read_text(encoding="utf-8").strip() + "\n" + json.dumps(payload)
