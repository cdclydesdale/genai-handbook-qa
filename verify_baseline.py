"""Compare two local pytest JUnit reports with persisted MLflow assessments."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

from handbook_data import DATASET, load_cases
from smoke import settings


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(directory):
    client, name = settings()
    experiment = client.get_experiment_by_name(name)
    cases = {c.id: c for c in load_cases()}
    expected = json.loads(DATASET.with_name("expected_scores.json").read_text())
    metrics = {"groundedness", "answer_relevance", "correctness", "completeness",
               "appropriate_abstention", "context_relevance", "context_sufficiency"}
    require(set(cases) == set(expected), "Dataset and baseline IDs differ")
    previous = None
    seen_runs, seen_traces = set(), set()
    report = []
    for filename in ("run1.xml", "run2.xml"):
        suite = ElementTree.parse(directory / filename).getroot()
        nodes, checked = set(), {}
        for test in suite.iter("testcase"):
            node = test.attrib["classname"] + "::" + test.attrib["name"]
            require(node not in nodes, f"Duplicate test: {node}")
            nodes.add(node)
            require(not any(test.find(k) is not None for k in ("failure", "error", "skipped")),
                    f"Unsuccessful test: {node}")
            if not test.attrib["name"].startswith("test_handbook_scores["):
                continue
            props = {p.get("name"): p.get("value") for p in test.findall("properties/property")}
            rid, tid = props["run_id"], props["trace_id"]
            require(rid not in seen_runs and tid not in seen_traces, f"Reused IDs: {node}")
            seen_runs.add(rid)
            seen_traces.add(tid)
            run, trace = client.get_run(rid), client.get_trace(tid)
            cid = trace.info.tags["case_id"]
            require(cid not in checked and f"[{cid}-" in node, f"Case mismatch: {node}")
            require(run.info.experiment_id == trace.info.experiment_id == experiment.experiment_id
                    and trace.info.trace_metadata["mlflow.sourceRun"] == rid, f"Wrong run: {cid}")
            require(run.info.status == "FINISHED" and str(trace.info.state) == "OK", cid)
            span = trace.data.spans[0]
            require(span.inputs == cases[cid].model_inputs()
                    and span.outputs == {"answer": cases[cid].answer}, f"Evidence mismatch: {cid}")
            scores = trace.info.assessments
            require(len(scores) == len(metrics) and {a.name for a in scores} == metrics, cid)
            for a in scores:
                require(a.rationale and a.value == (a.name not in expected[cid]["failures"]),
                        f"{cid} invalid assessment: {a.name}")
            for key in ("judge_errors", "disagreements"):
                require(run.data.metrics[key] == 0, f"{cid}: {key}")
            checked[cid] = {"run_id": rid, "trace_id": tid}
        require(set(checked) == set(cases), f"Missing cases in {filename}")
        require(previous is None or nodes == previous, "Test IDs changed between runs")
        previous = nodes
        report.append({"file": filename, "passed": len(nodes), "tests": sorted(nodes), "cases": checked})
    (directory / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(previous)} matching tests, {len(seen_traces)} traces, "
          f"{len(seen_traces) * len(metrics)} verified assessments")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
