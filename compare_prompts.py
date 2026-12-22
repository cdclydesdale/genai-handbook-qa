"""Paired offline runs on generated answers, independent of sample labels."""
from dataclasses import replace
import os
from statistics import mean
from time import perf_counter_ns

import mlflow
from mlflow.entities import AssessmentSource, SpanType

from evaluate import JUDGE, answer_passes, score
from handbook import build_prompt
from handbook_data import load_cases
from smoke import settings
from trace_handbook import offline_answer


def run_version(version, cases, *, run_name=None):
    tags = {"model": "offline-extractive", "judge": JUDGE, "prompt_version": version,
            "environment": os.getenv("RUN_ENVIRONMENT", "local")}
    source = AssessmentSource(source_type="CODE", source_id=JUDGE)
    rows = []
    with mlflow.start_run(run_name=run_name or f"comparison-{version}", tags=tags) as run:
        for case in cases:
            prompt = build_prompt(**case.model_inputs(), version=version)
            with mlflow.start_span(name="compare_answer", span_type=SpanType.CHAIN) as span:
                mlflow.update_current_trace(tags={**tags, "case_id": case.id})
                span.set_inputs({**case.model_inputs(), "prompt": prompt})
                start = perf_counter_ns()
                answer = offline_answer(prompt)
                elapsed = (perf_counter_ns() - start) / 1e6
                span.set_outputs({"answer": answer})
            mlflow.flush_trace_async_logging()
            row = dict(id=case.id, trace_id=span.trace_id, prompt=prompt, answer=answer,
                       response_ms=elapsed)
            rows.append(row)
            try:
                scores = score(replace(case, answer=answer))
            except ValueError as exc:
                row.update(verdict="error", error=str(exc))
                mlflow.log_feedback(trace_id=span.trace_id, name="judge_error", source=source, error=exc)
                continue
            for name, result in scores.items():
                mlflow.log_feedback(trace_id=span.trace_id, name=name, source=source, **result)
            row.update(scores=scores, verdict="pass" if answer_passes(scores) else "fail")
        metrics = {v: sum(row["verdict"] == v for row in rows) for v in ("pass", "fail", "error")}
        metrics["mean_response_ms"] = mean(row["response_ms"] for row in rows)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(rows, "results.json")
        print(version, run.info.run_id, metrics, flush=True)
        return run.info.run_id, rows


def compare():
    _, experiment = settings()
    mlflow.set_experiment(experiment)
    cases = load_cases()
    runs = [run_version(v, cases) for v in ("v1", "v2")]
    for left, right in zip(runs[0][1], runs[1][1], strict=True):
        print(left["id"], left["verdict"], right["verdict"],
              "same answer" if left["answer"] == right["answer"] else "changed answer")
    if any(row["verdict"] == "error" for _, rows in runs for row in rows):
        raise RuntimeError("Review judge errors before comparing answers")
    return runs


if __name__ == "__main__":
    compare()
