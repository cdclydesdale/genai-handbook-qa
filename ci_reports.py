"""Prepare offline evidence. Never publish raw XML, logs or environment data."""
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    root = Path("reports")
    page = (root / "tests.html").read_text()
    match = re.search(r'data-jsonblob="([^"]+)"', page)
    data = json.loads(html.unescape(match[1]))
    data["environment"] = {}
    outcomes = {}
    for name, rows in data["tests"].items():
        if len(rows) != 1:
            raise ValueError("Duplicate or incomplete case")
        row = rows[0]
        outcomes[name] = row["result"]
        row.update(log="", extras=[])
    if not outcomes:
        raise ValueError("No test results")
    page = page[:match.start(1)] + html.escape(json.dumps(data)) + page[match.end(1):]
    xml = ET.parse(root / "tests.xml")
    runs = [p.attrib["value"] for p in xml.findall(".//property[@name='run_id']")]
    if any(not re.fullmatch("[0-9a-f]{32}", r) for r in runs):
        raise ValueError("Invalid MLflow run ID")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dest = root / "reviewed"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(root / "coverage", dest / "coverage", ignore=shutil.ignore_patterns(".gitignore"))
    (dest / "tests.html").write_text(page)
    for path in dest.rglob("*"):
        if path.is_file() and re.search(rb"sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[a-zA-Z0-9]{30,}|BEGIN [A-Z ]*PRIVATE KEY|test-only-key-must-never-be-traced", path.read_bytes()):
            raise ValueError("Possible credential in report")
    manifest = dict(commit=sha, lock=digest("uv.lock"), outcomes=outcomes, runs=runs,
                    fixtures={str(p): digest(p) for p in sorted(Path("datasets").glob("*.json"))},
                    files={str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()})
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    passed = list(outcomes.values()).count("Passed")
    summary = f"Offline suite at {sha}: {passed}/{len(outcomes)} passed. No live provider calls. MLflow runs: " + ", ".join(runs)
    print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print(summary, file=out)
    if passed != len(outcomes) or len(runs) != 8:
        raise SystemExit("Check failed cases, skips or missing evaluation runs")


if __name__ == "__main__":
    prepare()
