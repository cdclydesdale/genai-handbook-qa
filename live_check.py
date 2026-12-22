"""One manually authorized provider probe with local SQLite tracking."""
import os
import re

import httpx
import mlflow

from handbook import build_prompt
from regression import CASES
from smoke import settings


def check():
    key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("HANDBOOK_MODEL")
    if not key or not model:
        raise SystemExit("Missing provider configuration")
    case = next(c for c in CASES if c["id"] == "RG01-repeat")
    prompt = build_prompt(case["question"], case["passages"])
    if len(prompt.encode()) > 1024:
        raise SystemExit("Prompt exceeds input budget")
    client, experiment = settings()
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="live-RG01", tags={"model": model}) as run:
        with mlflow.start_span(name="live_answer", span_type="LLM") as span:
            span.set_inputs({"case": case["id"]})
            try:
                response = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model, "max_completion_tokens": 64,
                          "messages": [{"role": "user", "content": prompt}]},
                    timeout=30,
                )
                response.raise_for_status()
                choice = response.json()["choices"][0]
                answer = choice["message"]["content"]
                if not isinstance(answer, str) or not answer.strip() or choice["finish_reason"] != "stop":
                    raise ValueError()
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
                verdict = "provider_error"
            else:
                numbers = re.findall(r"\d+", answer)
                correct = numbers == [str(case["expected_days"])] and re.search(r"\b20\s+days\b", answer, re.I)
                verdict = "pass" if correct else "quality_failure"
                mlflow.log_metric("expected_days_match", float(bool(correct)))
            span.set_outputs({"verdict": verdict})
            mlflow.set_tag("verdict", verdict)
        mlflow.flush_trace_async_logging()
        if not client.get_trace(span.trace_id):
            raise RuntimeError("Missing trace")
        summary = f"RG01 {verdict} run={run.info.run_id} trace={span.trace_id}"
        print(summary)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
                print(summary, file=out)
        if verdict != "pass":
            raise SystemExit(1)


if __name__ == "__main__":
    check()
