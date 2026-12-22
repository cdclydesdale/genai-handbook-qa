"""Compare downloaded offline HTML evidence against a clean local report."""
import html
import json
from pathlib import Path
import re
import subprocess
import sys

from ci_reports import digest


def inspect(root):
    record = json.loads((root / "manifest.json").read_text())
    required = {"tests.html", "coverage/index.html", "coverage/regression_py.html"}
    if not required <= record["files"].keys():
        raise ValueError("Missing report files")
    for name, checksum in record["files"].items():
        if name == "coverage/.gitignore":  # GitHub omits hidden files from artifacts.
            continue
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != checksum:
            raise ValueError(f"Bad report checksum: {name}")
    page = (root / "tests.html").read_text()
    data = json.loads(html.unescape(re.search(r'data-jsonblob="([^"]+)"', page)[1]))
    outcomes = record["outcomes"]
    if set(data["tests"]) != set(outcomes) or not outcomes:
        raise ValueError("HTML case list differs from manifest")
    for name, rows in data["tests"].items():
        if len(rows) != 1 or rows[0]["result"] != "Passed" or outcomes[name] != "Passed":
            raise ValueError(f"Expected one passing result for {name}")
    if "regression_py.html" not in (root / "coverage/index.html").read_text():
        raise ValueError("Missing regression coverage link")
    if len(set(record["runs"])) != 8:
        raise ValueError("Expected eight distinct MLflow evaluation runs")
    return record


def compare(local, remote):
    a, b = inspect(local), inspect(remote)
    for field in ("commit", "lock", "fixtures", "outcomes"):
        if a[field] != b[field]:
            raise ValueError(f"Local and CI differ: {field}")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if a["commit"] != sha or a["lock"] != digest("uv.lock"):
        raise ValueError("Check out the tested commit and locked dependencies")
    if a["fixtures"] != {str(p): digest(p) for p in sorted(Path("datasets").glob("*.json"))}:
        raise ValueError("Dataset changed")
    print(f"{sha}: {len(a['outcomes'])} matching passes. CI runs:", *b["runs"])


if __name__ == "__main__":
    compare(Path("reports/reviewed"), Path(sys.argv[1]))
