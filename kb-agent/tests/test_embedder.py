from types import SimpleNamespace

import pytest
from google.genai import errors

from kb.embedder import GeminiEmbedder, HashEmbedder


class FakeModels:
    def __init__(self, fail_times=0, code=429):
        self.fail_times = fail_times
        self.code = code
        self.tasks = []

    def embed_content(self, model, contents, config):
        self.tasks.append(config.task_type)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise errors.APIError(self.code, {"error": {"message": "limit"}})
        vec = SimpleNamespace(values=[3.0, 4.0] + [0.0] * 6)
        return SimpleNamespace(embeddings=[vec for _ in contents])


def make(models):
    emb = GeminiEmbedder(dim=8, pause=0)
    emb._client = SimpleNamespace(models=models)
    return emb


def test_task_types_differ_for_documents_and_queries():
    models = FakeModels()
    emb = make(models)
    emb.embed_documents(["a", "b"])
    emb.embed_query("q")
    assert models.tasks == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def test_retry_on_429_then_success():
    models = FakeModels(fail_times=2)
    emb = make(models)
    vectors = emb.embed_documents(["a"])
    assert emb.calls == 3 and len(vectors) == 1
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])


def test_other_errors_are_not_retried():
    emb = make(FakeModels(fail_times=5, code=400))
    with pytest.raises(errors.APIError):
        emb.embed_query("q")
    assert emb.calls == 1


def test_hash_embedder_is_deterministic():
    a, b = HashEmbedder(), HashEmbedder()
    assert a.embed_query("кошик") == b.embed_query("кошик")
    assert a.name != HashEmbedder(dim=128).name
