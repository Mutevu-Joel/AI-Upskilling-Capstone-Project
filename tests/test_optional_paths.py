"""Test optional interfaces with small fakes, not downloaded weights or invented model scores."""

import hashlib
import io
import json
import sys
from types import SimpleNamespace

import pytest

from msituguide.config import Settings
from msituguide.evaluation import benchmark
from msituguide.generation import GemmaGenerator, ModelUnavailable
from msituguide.retrieval import Retriever, SemanticIndex, build_embeddings
from msituguide.service import Guide
from msituguide.storage import write_json
from msituguide.training import train_lora


def test_hybrid_rrf_is_deterministic(corpus):
    semantic = SimpleNamespace(search=lambda query, limit: [(2, 0.9), (0, 0.8)])
    retriever = Retriever(corpus, semantic)
    results = retriever.search("honey association", 3)
    assert results[0].passage.id == "p1"
    assert results[0].method == "bm25+e5-rrf"
    assert results == retriever.search("honey association", 3)


def test_benchmark_runs_real_interface_three_arms_and_leaves_ratings_blank(corpus, tmp_path):
    class ModelFixture:
        resolved_revision = "fixture-commit-not-a-real-model"
        calls = []

        def complete(self, question, hits):
            self.calls.append([hit.passage.id for hit in hits])
            return json.dumps(
                {"disposition": "refer", "answer": "Synthetic test output.", "passage_ids": []}
            )

    from msituguide.models import EvaluationCase

    model = ModelFixture()
    case = EvaluationCase(
        id="fixture-en",
        scenario_id="fixture",
        split="test",
        language="en",
        question="What is a forest honey agreement?",
        topic="honey",
        expected_disposition="answer",
        relevant_sections=[],
        reference_notes="Synthetic test only",
    )
    manifest = benchmark(Guide(corpus, Retriever(corpus), model), [case], tmp_path)
    assert manifest["rows"] == 3
    assert model.calls[0] == []
    assert model.calls[1]
    assert "same-model-with-retrieval" in (tmp_path / "human-review.csv").read_text()


def test_gemma_loader_does_not_run_on_constructor():
    generator = GemmaGenerator(Settings())
    assert generator.model is None and generator.resolved_revision is None


def test_quantized_cpu_is_explicit_error(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoConfig=object, AutoModelForCausalLM=object, AutoTokenizer=object),
    )
    with pytest.raises(ModelUnavailable, match="CUDA"):
        GemmaGenerator(Settings(quantization="int4"))._load()


def test_gated_model_error_is_actionable_and_not_a_fake_answer(monkeypatch):
    class ConfigFixture:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise OSError("private request detail not for display")

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), float32="float32")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=ConfigFixture, AutoModelForCausalLM=object, AutoTokenizer=object
        ),
    )
    with pytest.raises(ModelUnavailable, match="hf auth login") as failure:
        GemmaGenerator(Settings())._load()
    assert "private request" not in str(failure.value)


def test_training_does_not_start_without_reviewed_export(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_lora(tmp_path, tmp_path / "output", Settings())


def embedding_modules(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))

    class EncoderFixture:
        def __init__(self, *args, **kwargs):
            self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())

        def encode(self, texts, **kwargs):
            return np.array([[1.0, 0.0] for _ in texts], dtype="float32")

    class IndexFixture:
        def __init__(self, dimensions):
            self.vectors = None

        def add(self, vectors):
            self.vectors = vectors

        def search(self, query, limit):
            return np.array([[1.0, -1.0]]), np.array([[0, -1]])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=EncoderFixture)
    )
    monkeypatch.setitem(
        sys.modules,
        "faiss",
        SimpleNamespace(IndexFlatIP=IndexFixture, omp_set_num_threads=lambda _: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(model_info=lambda _: SimpleNamespace(sha="pinned-fixture-sha")),
    )
    return np


def test_embedding_manifest_integrity_and_stale_index(corpus, tmp_path, monkeypatch):
    embedding_modules(monkeypatch)
    manifest = build_embeddings(corpus, tmp_path, "test-encoder")
    assert manifest["revision"] == "pinned-fixture-sha"
    assert manifest["passage_count"] == 3
    index = SemanticIndex(corpus, tmp_path, "test-encoder")
    assert index.search("test") == [(0, 1.0)]
    with pytest.raises(ValueError, match="stale"):
        SemanticIndex(corpus, tmp_path, "different-model")
    (tmp_path / "embeddings.npy").write_bytes(b"not valid numpy")
    with pytest.raises(ValueError, match="checksum"):
        SemanticIndex(corpus, tmp_path, "test-encoder")


def test_embedding_shape_and_missing_index_fail(corpus, tmp_path, monkeypatch):
    np = embedding_modules(monkeypatch)
    with pytest.raises(FileNotFoundError, match="embed"):
        SemanticIndex(corpus, tmp_path, "test-encoder")
    manifest = build_embeddings(corpus, tmp_path, "test-encoder")
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((1, 2), dtype="float32"))
    (tmp_path / "embeddings.npy").write_bytes(buffer.getvalue())
    write_json(
        tmp_path / "embedding-manifest.json",
        {**manifest, "sha256": hashlib.sha256(buffer.getvalue()).hexdigest()},
    )
    with pytest.raises(ValueError, match="matrix"):
        SemanticIndex(corpus, tmp_path, "test-encoder")
