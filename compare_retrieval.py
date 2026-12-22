"""Compare fixed evidence and Chroma top-1/top-2 with the same offline responder."""
from dataclasses import replace
from statistics import mean

import mlflow
from mlflow.entities import AssessmentSource, SpanType

from evaluate import JUDGE, answer_passes, score
from handbook import PROMPT_VERSION, build_prompt
from handbook_data import load_cases
from retrieval import context_scores, handbook_index, retrieve
from smoke import settings
from trace_handbook import offline_answer


def evaluate_case(case, collection, k):
    with mlflow.start_span(name="handbook_retrieval", span_type=SpanType.CHAIN) as root:
        root.set_inputs({"question": case.question})
        mlflow.update_current_trace(tags={"case_id": case.id, "retrieval": f"top-{k}" if k else "fixed"})
        with mlflow.start_span(name="passages", span_type=SpanType.RETRIEVER) as span:
            span.set_inputs({"question": case.question, "k": k})
            docs = retrieve(collection, case.question, k) if k else [
                {"page_content": p} for p in case.passages]
            span.set_outputs([{"page_content": d["page_content"],
                               "metadata": {key: val for key, val in d.items() if key != "page_content"}}
                              for d in docs])
        passages = [d["page_content"] for d in docs]
        with mlflow.start_span(name="offline_generation", span_type=SpanType.LLM) as span:
            prompt = build_prompt(case.question, passages)
            span.set_inputs({"prompt": prompt})
            answer = offline_answer(prompt)
            span.set_outputs({"answer": answer})
        root.set_outputs({"answer": answer})
    quality = context_scores(passages, case.facts)
    # TC08's original abstention label assumes no passages. Reassess it after retrieval.
    behavior = "answer" if quality["sufficient"] else "abstain"
    row = dict(id=case.id, trace_id=root.trace_id, documents=docs, answer=answer,
               behavior=behavior, **quality)
    try:
        scores = score(replace(case, passages=tuple(passages), answer=answer, behavior=behavior))
    except ValueError as error:
        return dict(row, error=str(error))
    return dict(row, scores=scores, passed=answer_passes(scores))


def compare():
    _, name = settings()
    mlflow.set_experiment(name)
    cases = load_cases()
    source = AssessmentSource(source_type="CODE", source_id=JUDGE)
    with handbook_index() as db, mlflow.start_run(run_name="retrieval-comparison", tags={
        "model": "offline-extractive", "prompt_version": PROMPT_VERSION, "judge": JUDGE,
        "embedding": "all-MiniLM-L6-v2", "distance": "cosine"}) as run:
        print("Run", run.info.run_id, flush=True)
        for k in (0, 1, 2):
            mode = f"top{k}" if k else "fixed"
            rows = [evaluate_case(c, db, k) for c in cases]
            mlflow.flush_trace_async_logging()
            mlflow.log_dict(rows, f"{mode}.json")
            for row in rows:
                for metric, value in row.get("scores", {}).items():
                    mlflow.log_feedback(trace_id=row["trace_id"], source=source, name=metric, **value)
            metrics = {"mean_precision": mean(r["precision"] for r in rows),
                       "mean_recall": mean(r["recall"] for r in rows if r["recall"] is not None),
                       "sufficient": sum(r["sufficient"] for r in rows),
                       "answer_passes": sum(r.get("passed", False) for r in rows),
                       "judge_errors": sum("error" in r for r in rows)}
            mlflow.log_metrics({f"{mode}_{key}": val for key, val in metrics.items()})
            print(mode, metrics, flush=True)
            if metrics["judge_errors"]:
                raise RuntimeError(f"Inspect {mode}.json for scoring errors")


if __name__ == "__main__":
    compare()
