"""Mechanical coverage, not independent legal or translation-quality ratings."""

import json
from pathlib import Path

import pytest

from msituguide.guidance import load_guidance, source_guidance
from msituguide.models import Corpus, Question
from msituguide.retrieval import Retriever
from msituguide.service import Guide

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "web/tests/questions.json").read_text())


@pytest.fixture(scope="module")
def real_corpus():
    return Corpus.model_validate_json((ROOT / "web/public/corpus.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=[case["question"] for case in CASES])
def test_shared_everyday_question_fixtures(real_corpus, case):
    answer = Guide(real_corpus, Retriever(real_corpus)).answer(
        Question(text=case["question"], language=case["language"])
    )
    assert answer.disposition == case["disposition"]
    assert [item.topic_id for item in answer.guidance] == case["topics"]
    for item in answer.guidance:
        assert item.passage_ids
        assert set(item.passage_ids) <= {citation.passage_id for citation in answer.citations}
    originals = {passage.id: passage.text for passage in real_corpus.passages}
    assert all(citation.quote == originals[citation.passage_id] for citation in answer.citations)
    if answer.guidance:
        assert answer.backend == "source-guidance"
        assert len(answer.next_steps) == 3 and answer.research_only


@pytest.mark.parametrize(
    ("topic", "language"),
    [(topic, lang) for topic in load_guidance().topics for lang in ["en", "sw"]],
    ids=[f"{topic.id}-{lang}" for topic in load_guidance().topics for lang in ["en", "sw"]],
)
def test_every_topic_has_resolvable_source_anchors_in_both_languages(real_corpus, topic, language):
    items, hits = source_guidance(real_corpus, topic.title[language], language)
    assert topic.id in {item.topic_id for item in items}
    assert hits
    assert load_guidance().review_status == "pending"


def test_stale_or_missing_anchors_never_produce_a_summary(real_corpus):
    stale = real_corpus.model_copy(update={"fingerprint": "changed-corpus"})
    assert source_guidance(stale, "Can I graze?", "en") == ([], [])
    missing = real_corpus.model_copy(
        update={"passages": [p for p in real_corpus.passages if p.section != "64"]}
    )
    assert source_guidance(missing, "Can I graze?", "en") == ([], [])


def test_local_confirmation_keeps_helpful_general_rules_without_model_call(real_corpus):
    class MustNotGenerate:
        def complete(self, question, hits):
            raise AssertionError("Current local conditions cannot be delegated to a model")

    guide = Guide(real_corpus, Retriever(real_corpus), MustNotGenerate())
    answer = guide.answer(Question(text="Can I graze cattle in Karura today?"))
    assert answer.disposition == "refer" and answer.reason == "local_confirmation"
    assert answer.guidance[0].topic_id == "grazing" and answer.citations
    assert answer.backend == "source-guidance"  # Not passed off as Gemma inference.


def test_gemma_mode_still_calls_generator_with_anchored_evidence(real_corpus):
    class Capture:
        hits = None

        def complete(self, question, hits):
            self.hits = hits
            return json.dumps(
                {"disposition": "refer", "answer": "Fixture response only.", "passage_ids": []}
            )

    capture = Capture()
    answer = Guide(real_corpus, Retriever(real_corpus), capture).answer(
        Question(text="Can I graze?")
    )
    assert capture.hits and capture.hits[0].method == "source-anchored-guidance"
    assert answer.backend == "gemma" and not answer.guidance
