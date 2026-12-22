"""Calibrate a narrow, offline rubric against the handbook examples."""
import os
import re
from collections import Counter

import mlflow
from mlflow.entities import AssessmentSource

from handbook_data import load_cases
from smoke import settings

JUDGE = "handbook-rules-v1"
TOPICS = {
    "maternity": r"maternity leave",
    "annual": r"annual leave|leave and learning",
    "learning": r"learning",
    "remote": r"remotely|remote work",
    "probation": r"probation",
}
QUANTITY = re.compile(r"\$\d+|\b(?:\d+|three) (?:days?|weeks?)\b")
ABSTAIN = {"the handbook does not specify this.", "i cannot determine that from the supplied evidence.",
           "the supplied handbook evidence is insufficient."}


def topics(text):
    return {key for key, pattern in TOPICS.items() if re.search(pattern, text.lower())}


def claims(text, requested):
    result = set()
    for part in re.split(r"\s+and\s+|[.;]", text.lower()):
        if not part.strip():
            continue
        scope = topics(part) or requested
        amounts = QUANTITY.findall(part)
        if len(scope) != 1 or len(amounts) != 1 or re.search(r"\b(no|not|never)\b", part):
            raise ValueError("Ambiguous or unsupported claim format")
        result.add((next(iter(scope)), amounts[0].replace("three ", "3 ")))
    if not result:
        raise ValueError("No measurable claim")
    return result


def score(case):
    requested = topics(case.question)
    if not requested:
        raise ValueError("Unknown policy question")
    supplied = [claims(p, set()) for p in case.passages]
    evidence = set().union(*supplied)
    reference = set().union(*(claims(f, set()) for f in case.facts))
    abstained = case.answer.lower().strip() in ABSTAIN
    expected = case.behavior == "abstain"
    said = set() if abstained else claims(case.answer, requested)
    relevant = any(topic in requested for topic, _ in said)
    useful = sum(bool(p & reference) for p in supplied)
    results = {}

    def check(name, passed, reason):
        results[name] = {"value": passed, "rationale": reason}

    check("groundedness", said <= evidence,
          f"Claims absent from supplied evidence: {sorted(said - evidence)}")
    check("answer_relevance", expected if abstained else relevant,
          f"Requested {sorted(requested)}. Answer topics: {sorted(t for t, _ in said)}.")
    check("correctness", expected if abstained else bool(said) and said <= reference,
          f"Expected behavior: {case.behavior}. Non-reference claims: {sorted(said - reference)}")
    check("completeness", abstained if expected else reference <= said,
          "An abstention is required." if expected else f"Missing facts: {sorted(reference - said)}")
    check("appropriate_abstention", abstained == expected,
          f"Expected {case.behavior}. Observed {'abstain' if abstained else 'answer'}.")
    check("context_relevance", bool(supplied) and useful == len(supplied),
          f"{useful} of {len(supplied)} passages supply reference facts.")
    check("context_sufficiency", bool(reference) and reference <= evidence,
          f"Reference facts available: {len(reference & evidence)} of {len(reference)}.")
    return results


def answer_passes(results):
    return all(r["value"] for k, r in results.items() if not k.startswith("context_"))


def calibrate(cases, judge=score):
    _, name = settings()
    mlflow.set_experiment(name)
    source = AssessmentSource(source_type="CODE", source_id=JUDGE)
    rows, counts = [], Counter()
    tags = {"judge": JUDGE, "environment": os.getenv("RUN_ENVIRONMENT", "local")}
    with mlflow.start_run(run_name="handbook-calibration", tags=tags) as run:
        for case in cases:
            with mlflow.start_span(name="sample_answer", run_id=run.info.run_id) as span:
                mlflow.update_current_trace(tags={**tags, "case_id": case.id})
                span.set_inputs(case.model_inputs())
                span.set_outputs({"answer": case.answer})
            mlflow.flush_trace_async_logging()
            row = {"id": case.id, "trace_id": span.trace_id, "label": case.human_label}
            rows.append(row)
            try:
                results = judge(case)
            except ValueError as exc:
                row.update(verdict="error", error=str(exc))
                counts["judge_errors"] += 1
                mlflow.log_feedback(trace_id=span.trace_id, name="judge_error", source=source, error=exc)
                continue
            for metric, result in results.items():
                mlflow.log_feedback(trace_id=span.trace_id, name=metric, source=source, **result)
                counts[metric + "_passes"] += int(result["value"])
            passed = answer_passes(results)
            matches = passed == (case.human_label in {"correct", "appropriate_abstention"})
            row.update(scores=results, verdict="pass" if passed else "fail", agrees=matches)
            counts["answers_passed" if passed else "answers_failed"] += 1
            counts["agreements" if matches else "disagreements"] += 1
        for key in ("judge_errors", "disagreements", "agreements", "answers_passed", "answers_failed"):
            counts.setdefault(key, 0)
        mlflow.log_metrics(dict(counts))
        mlflow.log_dict(rows, "calibration.json")
    return run.info.run_id, rows


if __name__ == "__main__":
    run_id, rows = calibrate(load_cases())
    print("Run", run_id)
    for row in rows:
        print(row["id"], row["verdict"], row["trace_id"],
              [k for k, v in row.get("scores", {}).items() if not v["value"]])
    if any(not row.get("agrees") for row in rows):
        raise SystemExit(1)
