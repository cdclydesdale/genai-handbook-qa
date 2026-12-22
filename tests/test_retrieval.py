import pytest
from chromadb.api.types import EmbeddingFunction

from retrieval import context_scores, handbook_index, retrieve

pytestmark = pytest.mark.retrieval


class FixtureVectors(EmbeddingFunction):
    """Tiny deterministic vectors for testing Chroma without model downloads."""

    @staticmethod
    def name():
        return "handbook-test"

    def __init__(self):
        self.words = ("leave", "remote", "learning", "probation")

    @staticmethod
    def build_from_config(config):
        return FixtureVectors()


    def get_config(self):
        return {}


    def __call__(self, input):
        return [[float(word in text.lower()) for word in self.words] for text in input]


@pytest.fixture(scope="module")
def index():
    with handbook_index(FixtureVectors()) as collection:
        yield collection


@pytest.mark.integration
@pytest.mark.parametrize("case_id,k,precision,recall,sufficient", [
    ("TC04", 1, 0, None, False),
    ("TC06", 1, 1, 0.5, False),
    ("TC06", 2, 1, 1, True),
    ("TC07", 1, 1, 1, True),
    ("TC08", 1, 1, 1, True),
])
def test_search_quality(index, test_data, case_id, k, precision, recall, sufficient):
    case = next(c for c in test_data if c.id == case_id)
    docs = retrieve(index, case.question, k)
    assert len(docs) == k
    if case_id in ("TC07", "TC08"):
        assert docs[0]["id"] == "DOC-004"
    assert context_scores([d["page_content"] for d in docs], case.facts) == {
        "precision": precision, "recall": recall, "sufficient": sufficient}


@pytest.mark.unit
def test_distractor_does_not_reduce_recall():
    assert context_scores(["noise", "policy"], ["policy"]) == {
        "precision": 0.5, "recall": 1, "sufficient": True}


@pytest.mark.integration
def test_sufficient_evidence_can_still_fail_generation(index, test_data):
    import mlflow
    from compare_retrieval import evaluate_case
    from smoke import settings

    _, name = settings()
    mlflow.set_experiment(name)
    case = next(c for c in test_data if c.id == "TC07")
    with mlflow.start_run(run_name="retrieval-generation-check"):
        result = evaluate_case(case, index, 1)
        mlflow.flush_trace_async_logging()
    assert result["sufficient"]
    assert not result["passed"]
    assert not result["scores"]["completeness"]["value"]
