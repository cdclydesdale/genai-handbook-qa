"""Search the handbook independently of the test case answer keys."""
from contextlib import contextmanager
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from handbook import parse_handbook
from handbook_data import DATASET

IDS = {"Annual leave": "DOC-001", "Remote work": "DOC-002",
       "Learning": "DOC-003", "Probation": "DOC-004"}


@contextmanager
def handbook_index(encoder=None):
    sections = parse_handbook(DATASET.with_name("handbook.md").read_text(encoding="utf-8"))
    if sections.keys() != IDS.keys():
        raise ValueError("Update the stable document IDs for the changed handbook")
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection(
        name=f"handbook-{uuid4().hex}",
        embedding_function=encoder if encoder is not None else DefaultEmbeddingFunction(),
        configuration={"hnsw": {"space": "cosine"}},
    )
    try:
        collection.add(ids=list(IDS.values()), documents=[sections[k] for k in IDS],
                       metadatas=[{"section": k} for k in IDS])
        yield collection
    finally:
        client.delete_collection(collection.name)


def retrieve(collection, question, k=1):
    if not question.strip() or not 1 <= k <= len(IDS):
        raise ValueError("Expected a question and a valid result count")
    result = collection.query(query_texts=[question], n_results=k)
    return [{"id": key, "page_content": text, "distance": float(distance)}
            for key, text, distance in zip(result["ids"][0], result["documents"][0],
                                            result["distances"][0], strict=True)]


def context_scores(passages, facts):
    """Use the canonical policy sentences as the relevance judgments."""
    hits = set(passages) & set(facts)
    return {"precision": len(hits) / len(passages) if passages else 0.0,
            "recall": len(hits) / len(facts) if facts else None,
            "sufficient": bool(facts) and set(facts) <= set(passages)}
