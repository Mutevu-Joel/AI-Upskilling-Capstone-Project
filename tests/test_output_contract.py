"""Exercise the actual character-level schema parser without model downloads."""

import json

import pytest

from msituguide.generation import build_prompt, response_parser, response_schema
from msituguide.models import Question, SearchHit


def accepts(hits, payload):
    parser = response_parser(hits)
    value = json.dumps(payload, separators=(",", ":"))
    for character in value:
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return parser.can_end()


@pytest.fixture
def hits(corpus):
    return [SearchHit(passage=corpus.passages[0], score=1, method="fixture")]


def test_contract_accepts_english_and_kiswahili(hits):
    for answer in ["Synthetic fixture, not forestry advice.", "Huu ni mfano wa jaribio tu."]:
        assert accepts(
            hits,
            {"disposition": "answer", "answer": answer, "passage_ids": ["p1"]},
        )
    assert "JSON schema:" in build_prompt(Question(text="fixture question"), hits)


@pytest.mark.parametrize(
    "changes",
    [
        {"disposition": "a paragraph is not a status"},
        {"passage_ids": [{"passage_id": "p1"}]},
        {"passage_ids": ["forged-id"]},
        {"answer": "x" * 751},
        {"unexpected": "field"},
    ],
)
def test_contract_rejects_reproduced_structure_errors(hits, changes):
    payload = {"disposition": "answer", "answer": "Fixture only.", "passage_ids": ["p1"]}
    assert not accepts(hits, {**payload, **changes})


def test_no_evidence_contract_allows_only_empty_citation_list():
    payload = {"disposition": "refer", "answer": "Fixture only.", "passage_ids": []}
    assert accepts([], payload)
    assert not accepts([], {**payload, "passage_ids": ["p1"]})


def test_no_evidence_parser_keeps_native_free_text_cache_shortcut():
    parser = response_parser([])
    for character in '{"disposition":"refer","answer":"Synthetic':
        assert character in parser.get_allowed_characters()
        parser = parser.add_character(character)
    assert parser.shortcut_key()[0] == "json_freetext"
    assert not parser.can_end()


def test_each_request_has_fresh_schema(hits):
    response_schema(hits)["properties"]["answer"]["maxLength"] = 1
    assert response_schema(hits)["properties"]["answer"]["maxLength"] == 750


def test_retrieved_context_uses_fast_native_json_parser(hits):
    from lmformatenforcer import JsonSchemaParser

    assert isinstance(response_parser(hits), JsonSchemaParser)
