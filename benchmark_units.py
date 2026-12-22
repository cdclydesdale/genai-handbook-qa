"""Compare serial and two-worker offline unit runs using disjoint output paths."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter
import xml.etree.ElementTree as ET


def measure(folder, workers):
    folder.mkdir()
    started = perf_counter()
    subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-m", "unit", "-n", str(workers),
        "--allure-no-capture", f"--alluredir={folder}", f"--junitxml={folder}/tests.xml",
    ], check=True)
    elapsed = perf_counter() - started
    cases = {}
    for path in folder.rglob("*-result.json"):
        result = json.loads(path.read_text())
        node = next(label["value"] for label in result["labels"] if label["name"] == "pytest_id")
        if node in cases or result["status"] != "passed":
            raise ValueError(f"Duplicate or non-passing case: {node}")
        cases[node] = result["status"]
    xml = ET.parse(folder / "tests.xml")
    if not cases or len(xml.findall(".//testcase")) != len(cases):
        raise ValueError("Allure and pytest counts differ")
    return elapsed, cases


def main():
    Path("reports").mkdir(exist_ok=True)
    dest = Path(mkdtemp(prefix="units-", dir="reports"))
    times = {"serial": [], "parallel": []}
    baseline = None
    for repeat in range(3):
        order = (0, 2) if repeat % 2 == 0 else (2, 0)
        for workers in order:
            mode = "parallel" if workers else "serial"
            duration, cases = measure(dest / f"{mode}-{repeat}", workers)
            if baseline is None:
                baseline = cases
            elif cases != baseline:
                raise ValueError("Test IDs or outcomes differ from serial baseline")
            times[mode].append(round(duration, 3))
    report = dict(cases=baseline, seconds=times, medians={k: median(v) for k, v in times.items()})
    (dest / "summary.json").write_text(json.dumps(report, indent=2))
    print(dest, len(baseline), "matching cases", times, report["medians"])


if __name__ == "__main__":
    main()
