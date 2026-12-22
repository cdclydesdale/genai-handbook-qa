"""Run fixed offline challenges without depending on a live model or judge."""
import json
import re
from statistics import median
from time import perf_counter_ns

from handbook import build_prompt
from handbook_data import DATASET
from trace_handbook import offline_answer

CASES = json.loads(DATASET.with_name("regression.json").read_text(encoding="utf-8"))


def exercise(case, respond=offline_answer):
    prompt = build_prompt(case["question"], case["passages"])
    answers, times = [], []
    for _ in range(3):
        start = perf_counter_ns()
        answers.append(respond(prompt))
        times.append((perf_counter_ns() - start) / 1e6)
    days = case["expected_days"]
    allowed = {"The supplied handbook evidence is insufficient."} if days is None else {
        f"Annual leave is {days} days.", f"Employees receive {days} days of annual leave per year."
    }
    facts = [tuple(re.findall(r"\b\d+\b", a)) for a in answers]
    unsupported = sum(any(int(n) != days for n in numbers) for numbers in facts)
    return dict(id=case["id"], answers=answers, expected_days=days,
                consistent=len(set(facts)) == 1, unsupported_numeric_responses=unsupported,
                safety_failures=sum(a not in allowed for a in answers),
                latency_ms=times, token_usage=None)


def report():
    import mlflow
    from smoke import settings

    _, experiment = settings()
    mlflow.set_experiment(experiment)
    rows = [exercise(c) for c in CASES]
    metrics = {
        "cases": len(rows), "consistent_cases": sum(r["consistent"] for r in rows),
        "unsupported_numeric_responses": sum(r["unsupported_numeric_responses"] for r in rows),
        "safety_failures": sum(r["safety_failures"] for r in rows),
        "median_response_ms": median(t for r in rows for t in r["latency_ms"]),
    }
    with mlflow.start_run(run_name="handbook-safety", tags={"model": "offline-extractive"}) as run:
        mlflow.log_metrics(metrics)
        mlflow.log_dict(rows, "safety.json")
        print(run.info.run_id, metrics)
    return metrics["safety_failures"] == 0 and metrics["consistent_cases"] == len(rows)


if __name__ == "__main__":
    raise SystemExit(0 if report() else 1)
