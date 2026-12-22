"""Trace one fixed-evidence handbook question without a provider account."""
import json
import os

import mlflow
from mlflow.entities import SpanType

from handbook import PROMPT_VERSION, build_prompt
from handbook_data import load_cases
from smoke import settings


def offline_answer(prompt: str) -> str:
    """Echo relevant evidence for the annual-leave demo, never the answer key."""
    payload = json.loads(prompt.split("\n", 1)[1])
    if "annual leave" in payload["question"].lower():
        for passage in payload["passages"]:
            if "annual leave" in passage.lower():
                return passage
    return "The supplied handbook evidence is insufficient."


class HandbookChatbot:
    def __init__(self, responder):
        self.responder = responder
        self.history = []

    def answer(self, prompt):
        response = self.responder(prompt)
        self.history.append((prompt, response))
        return response


def trace_question(question, passages, *, case_id, chatbot=None):
    if chatbot is None:
        chatbot = HandbookChatbot(offline_answer)
    _, name = settings()
    mlflow.set_experiment(name)
    tags = {
        "case_id": case_id,
        "environment": os.getenv("RUN_ENVIRONMENT", "local"),
        "model": "offline-extractive",
        "prompt_version": PROMPT_VERSION,
    }
    try:
        with mlflow.start_run(run_name=f"handbook-{case_id}", tags=tags) as run:
            with mlflow.start_span(name="handbook_qa", span_type=SpanType.CHAIN) as root:
                mlflow.set_tag("trace_id", root.trace_id)
                root.set_inputs({"question": question})
                mlflow.update_current_trace(tags=tags)
                with mlflow.start_span(name="fixed_passages", span_type=SpanType.RETRIEVER) as retrieval:
                    retrieval.set_inputs({"query": question, "case_id": case_id})
                    documents = [{"page_content": p, "metadata": {"case_id": case_id}}
                                 for p in passages]
                    retrieval.set_outputs(documents)
                prompt = build_prompt(question, [doc["page_content"] for doc in documents])
                with mlflow.start_span(name="offline_generation", span_type=SpanType.LLM) as generation:
                    generation.set_inputs({"prompt": prompt})
                    answer = chatbot.answer(prompt)
                    generation.set_outputs({"answer": answer})
                root.set_outputs({"answer": answer})
    finally:
        mlflow.flush_trace_async_logging()
    return run.info.run_id, root.trace_id, answer


if __name__ == "__main__":
    case = next(c for c in load_cases() if c.id == "TC01")
    run_id, trace_id, answer = trace_question(**case.model_inputs(), case_id=case.id)
    print(f"Run {run_id}\nTrace {trace_id}\n{answer}")
