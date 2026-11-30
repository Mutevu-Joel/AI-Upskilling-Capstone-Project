import json

from msituguide.config import Settings
from scripts.run_research_comparison import DiagnosticGenerator, checks


def test_diagnostic_metrics_do_not_invent_human_quality_ratings():
    raw = json.dumps(
        {"disposition": "answer", "answer": "Synthetic fixture only.", "passage_ids": ["p1"]}
    )
    result = checks(raw, ["p1"], "en")
    assert result["schema_valid"] and result["ids_available"]
    assert result["factual_accuracy"] is None and result["citation_entailment"] is None
    assert result["human_reviewed"] is False
    assert not checks(raw, [], "en")["ids_available"]
    assert checks("not JSON", [], "en") == {"schema_valid": False}


def test_language_marker_check_is_explicitly_a_heuristic():
    def raw(answer):
        return json.dumps({"disposition": "refer", "answer": answer, "passage_ids": []})

    assert not checks(raw("This is an English fixture only."), [], "sw")[
        "requested_language_heuristic"
    ]
    assert checks(raw("Soma kifungu cha chanzo katika Kiingereza; hii si ruhusa."), [], "sw")[
        "requested_language_heuristic"
    ]


def test_diagnostic_decoder_is_matched_and_does_not_force_successful_ids():
    generator = DiagnosticGenerator(Settings())
    payload = json.dumps(
        {"disposition": "answer", "answer": "Fixture only.", "passage_ids": ["invented-fixture-id"]}
    )
    parser = generator._parser_for([])
    for character in payload:
        assert character in parser.get_allowed_characters()
        parser = parser.add_character(character)
    assert parser.can_end()
    assert generator.model is None  # This unit fixture never downloads or executes a model.
