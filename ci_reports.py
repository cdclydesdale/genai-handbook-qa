"""Prepare offline evidence. Never publish raw XML, logs or environment data."""
from collections import Counter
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


def prepare_allure(root, dest, outcomes):
    """Allow only offline test metadata, step summaries and trace IDs in CI."""
    raw = dest / "allure-results/offline"
    raw.mkdir(parents=True)
    counts = Counter()
    seen = set()
    for path in (root / "allure-results/offline").glob("*-result.json"):
        case = json.loads(path.read_text())
        labels = [x for x in case["labels"] if x["name"] in {"suite", "pytest_id"}]
        node = next(x["value"] for x in labels if x["name"] == "pytest_id")
        status = case["status"]
        if node in seen or outcomes.get(node, "").lower() != {"broken": "error"}.get(status, status):
            raise ValueError(f"Inconsistent pytest and Allure result for {node}")
        seen.add(node)
        counts[status] += 1
        clean = {k: case[k] for k in ("uuid", "name", "fullName", "start", "stop", "status", "testCaseId")}
        clean["historyId"] = hashlib.sha256(node.encode()).hexdigest()
        clean["labels"] = labels
        clean["steps"] = [{k: step[k] for k in ("name", "status", "start", "stop") if k in step}
                          for step in case.get("steps", [])]
        clean["parameters"] = [x for x in case.get("parameters", [])
                               if x["name"] == "trace_id" and re.fullmatch(r"tr-[0-9a-f]{32}", x["value"].strip("'"))]
        if status in {"failed", "broken"}:
            message = case.get("statusDetails", {}).get("message", "")
            assertion = re.search(r"assert [0-9]+ == [0-9]+", message)
            clean["statusDetails"] = {"message": assertion[0] if assertion else "See pytest job log"}
        (raw / path.name).write_text(json.dumps(clean))
    if seen != set(outcomes):
        raise ValueError("Missing Allure cases")
    subprocess.run(["allure", "generate", str(raw), "--single-file", "-o", str(dest / "allure")], check=True)
    return counts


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
    counts = prepare_allure(root, dest, outcomes)
    for path in dest.rglob("*"):
        if path.is_file() and re.search(rb"sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[a-zA-Z0-9]{30,}|BEGIN [A-Z ]*PRIVATE KEY|test-only-key-must-never-be-traced", path.read_bytes()):
            raise ValueError("Possible credential in report")
    manifest = dict(commit=sha, lock=digest("uv.lock"), outcomes=outcomes, runs=runs,
                    fixtures={str(p): digest(p) for p in sorted(Path("datasets").glob("*.json"))},
                    files={str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()})
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    passed = list(outcomes.values()).count("Passed")
    summary = f"Offline suite at {sha}: {passed}/{len(outcomes)} passed. No live provider calls. MLflow runs: " + ", ".join(runs)
    seconds = float(xml.find("testsuite").attrib["time"])
    summary += (f"\n\n| Offline | Passed | Failed | Broken | Skipped | Duration |\n"
                f"|---|---:|---:|---:|---:|---:|\n"
                f"| pytest | {counts['passed']} | {counts['failed']} | {counts['broken']} | "
                f"{counts['skipped']} | {seconds:.2f}s |")
    print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print(summary, file=out)
    if passed != len(outcomes) or len(runs) != 8:
        raise SystemExit("Check failed cases, skips or missing evaluation runs")


if __name__ == "__main__":
    prepare()
