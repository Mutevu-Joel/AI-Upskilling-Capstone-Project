import json

import pytest

from msituguide.evaluation import benchmark, evaluate, load_cases, summarize_review
from msituguide.models import Corpus, EvaluationCase, Source
from msituguide.retrieval import Retriever
from msituguide.service import Guide
from msituguide.storage import corpus_fingerprint
from msituguide.training import encode_example, export_training, load_export


def make_case(**updates):
    return EvaluationCase.model_validate(
        {
            "id": "test-en",
            "scenario_id": "test",
            "split": "train",
            "language": "en",
            "question": "What is a forest honey agreement?",
            "topic": "honey",
            "expected_disposition": "answer",
            "relevant_sections": [{"source_id": "test-source", "section": "1"}],
            "reference_notes": "Synthetic test only",
            **updates,
        }
    )


def test_candidate_dataset_is_paired_grouped_and_not_gold():
    cases = load_cases()
    assert len(cases) == 100
    assert sum(c.split == "train" for c in cases) == 60
    assert sum(c.split == "validation" for c in cases) == 20
    assert sum(c.split == "test" for c in cases) == 20
    for scenario in {c.scenario_id for c in cases}:
        pair = [c for c in cases if c.scenario_id == scenario]
        assert {c.language for c in pair} == {"en", "sw"}
        assert len({c.split for c in pair}) == 1
    assert all(c.review_status == "pending" and c.reference_answer is None for c in cases)


def test_leakage_and_duplicate_questions_rejected(tmp_path):
    path = tmp_path / "cases.jsonl"
    first = make_case()
    second = make_case(
        id="test-sw", language="sw", question="Nini kuhusu asali msituni?", split="test"
    )
    path.write_text(first.model_dump_json() + "\n" + second.model_dump_json())
    with pytest.raises(ValueError, match="leakage"):
        load_cases(path)
    path.write_text(
        first.model_dump_json()
        + "\n"
        + make_case(id="another", scenario_id="other").model_dump_json()
    )
    with pytest.raises(ValueError, match="Duplicate question"):
        load_cases(path)


def test_mechanical_report_makes_no_accuracy_claim(corpus, tmp_path):
    report = evaluate(Guide(corpus, Retriever(corpus)), [make_case()], tmp_path)
    assert report["groups"]["all"]["candidate_section_hit_at_k"] == 1.0
    assert report["expert_reviewed_cases"] == 0
    assert "do not measure factual accuracy" in report["warning"]
    assert (tmp_path / "retrieval-routing.json").exists()


def test_benchmark_rejects_evidence_mode(corpus, tmp_path):
    with pytest.raises(ValueError, match="Gemma"):
        benchmark(Guide(corpus, Retriever(corpus)), [make_case()], tmp_path)


def test_blank_human_ratings_stay_unmeasured(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text(
        "system,language,factual_accuracy,citation_entailment,appropriate_action,meaning_preserved,reviewer\nrag,sw,,,,,\n"
    )
    report = summarize_review(path)["systems"]["rag"]
    assert report["factual_accuracy"]["rate"] is None
    assert report["meaning_preserved"]["reviewed"] == 0
    path.write_text(
        "system,language,factual_accuracy,citation_entailment,appropriate_action,meaning_preserved,reviewer\nrag,sw,1,0,1,1,Reviewer\n"
    )
    assert summarize_review(path)["systems"]["rag"]["citation_entailment"]["rate"] == 0


def test_training_export_requires_real_review(corpus, tmp_path):
    guide = Guide(corpus, Retriever(corpus))
    with pytest.raises(ValueError, match="Source review"):
        export_training(guide, [make_case()], tmp_path)


def test_approved_export_keeps_test_out_and_detects_tampering(corpus, tmp_path):
    approved_source = Source.model_validate(
        {
            **corpus.sources[0].model_dump(),
            "review_status": "approved",
            "reviewed_by": "Fixture reviewer",
        }
    )
    data = {**corpus.model_dump(mode="json"), "sources": [approved_source.model_dump(mode="json")]}
    approved_corpus = Corpus.model_validate({**data, "fingerprint": corpus_fingerprint(data)})
    guide = Guide(approved_corpus, Retriever(approved_corpus))
    with pytest.raises(ValueError, match="reference answer"):
        export_training(guide, [make_case()], tmp_path)
    train = make_case(
        review_status="approved",
        reviewed_by="Fixture reviewer",
        reference_answer="The synthetic fixture describes honey in an agreement.",
    )
    val = make_case(
        id="val-en",
        scenario_id="val",
        split="validation",
        review_status="approved",
        reviewed_by="Fixture reviewer",
        reference_answer="The synthetic fixture mentions a forest agreement.",
    )
    heldout = make_case(id="heldout", scenario_id="heldout", split="test")
    manifest = export_training(guide, [train, val, heldout], tmp_path)
    assert manifest["test_included"] is False
    rows, validation, _ = load_export(tmp_path)
    assert len(rows) == len(validation) == 1
    assert "heldout" not in (tmp_path / "train.jsonl").read_text()
    assert json.loads(rows[0]["output"])["passage_ids"] == ["p1"]
    (tmp_path / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        load_export(tmp_path)


class TokenizerFixture:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        if len(messages) == 1:
            return [1, 2, 3]
        return [1, 2, 3, 4, 5, 6]


def test_prompt_loss_mask_and_token_budget():
    row = {"id": "fixture", "input": "question", "output": "answer"}
    encoded = encode_example(TokenizerFixture(), row, 10)
    assert encoded["labels"] == [-100, -100, -100, 4, 5, 6]
    assert encoded["attention_mask"] == [1] * 6
    with pytest.raises(ValueError, match="budget"):
        encode_example(TokenizerFixture(), row, 5)
