import hashlib
import json

import pytest

from msituguide.config import Settings
from msituguide.models import EvaluationCase
from msituguide.research import export_research_training
from msituguide.retrieval import Retriever
from msituguide.service import Guide, create_guide
from msituguide.storage import write_json
from msituguide.training import load_export


def case(identifier, split, language="en", question="forest honey agreement"):
    return EvaluationCase(
        id=identifier,
        scenario_id=identifier,
        split=split,
        language=language,
        question=question,
        topic="fixture",
        expected_disposition="answer",
        relevant_sections=[],
        reference_notes="Synthetic fixture only",
    )


def test_research_export_preserves_pending_status_and_held_out_scenarios(corpus, tmp_path):
    guide = Guide(corpus, Retriever(corpus))
    manifest = export_research_training(
        guide, [case("a", "train"), case("b", "validation", "sw"), case("c", "test")], tmp_path
    )
    assert manifest["human_approved"] is False and manifest["reviewed_by"] == []
    assert manifest["source_review"] == {"test-source": "pending"}
    assert manifest["held_out_scenarios"] == ["c"]
    with pytest.raises(ValueError, match="--research"):
        load_export(tmp_path)
    train, validation, _ = load_export(tmp_path, allow_research=True)
    for row in [*train, *validation]:
        quote = row["target_provenance"]["quote"]
        assert quote in corpus.passages[0].text
        assert quote in json.loads(row["output"])["answer"]
        assert json.loads(row["output"])["passage_ids"] == ["p1"]
        assert row["human_approved"] is False
    assert "Kiingereza" in json.loads(validation[0]["output"])["answer"]
    assert all(row["scenario_id"] != "c" for row in train + validation)
    with pytest.raises(ValueError, match="not overwritten"):
        export_research_training(guide, [], tmp_path)


def test_research_scenario_leakage_is_rejected(corpus, tmp_path):
    a = case("a", "train")
    b = case("b", "test").model_copy(update={"scenario_id": "a"})
    with pytest.raises(ValueError, match="leakage"):
        export_research_training(Guide(corpus, Retriever(corpus)), [a, b], tmp_path)


def test_research_policy_targets_are_not_invented_legal_answers(corpus, tmp_path):
    export_research_training(
        Guide(corpus, Retriever(corpus)),
        [
            case("a", "train", question="Can I collect firewood today?"),
            case("b", "validation", "sw", "Msitu"),
        ],
        tmp_path,
    )
    train, validation, _ = load_export(tmp_path, allow_research=True)
    assert json.loads(train[0]["output"])["disposition"] == "refer"
    assert json.loads(validation[0]["output"])["disposition"] == "clarify"
    assert train[0]["target_provenance"]["kind"] == "application_policy_template"


def test_research_adapter_requires_explicit_opt_in_and_checks_artifact(corpus, tmp_path):
    write_json(tmp_path / "corpus.json", corpus.model_dump(mode="json"))
    adapter = tmp_path / "experiment" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "fixture.txt").write_text("fixture only")
    write_json(
        adapter.parent / "experiment.json",
        {
            "training_kind": "unreviewed_extractive_contract",
            "base_model": "google/gemma-3-1b-it",
            "base_revision": "a" * 40,
            "data": {"corpus_fingerprint": corpus.fingerprint},
            "adapter_sha256": {"fixture.txt": hashlib.sha256(b"fixture only").hexdigest()},
        },
    )
    settings = Settings(data_dir=tmp_path, backend="gemma", adapter_dir=adapter)
    with pytest.raises(ValueError, match="unreviewed research"):
        create_guide(settings)
    allowed = settings.model_copy(update={"allow_research_adapter": True})
    assert create_guide(allowed).generator.model is None
    (adapter / "fixture.txt").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        create_guide(allowed)
