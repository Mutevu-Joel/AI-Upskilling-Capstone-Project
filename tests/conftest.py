from datetime import date

import pytest

from msituguide.models import Corpus, Passage, Source
from msituguide.storage import corpus_fingerprint


@pytest.fixture
def source() -> Source:
    return Source(
        id="test-source",
        title="Synthetic test document — not legislation",
        url="https://forestry.go.ke/test.pdf",
        publisher="Test suite",
        version="Fixture 1",
        legal_status="published_reference",
        checked_on=date(2026, 11, 30),
        sha256="0" * 64,
        body_start_page=1,
        notes="Not an authoritative source",
        reuse_notes="Test fixture",
    )


@pytest.fixture
def corpus(source: Source) -> Corpus:
    passages = [
        Passage(
            id="p1",
            source_id=source.id,
            page=1,
            section="1",
            text="Synthetic fixture: forest honey and beekeeping are discussed in an association management agreement.",
        ),
        Passage(
            id="p2",
            source_id=source.id,
            page=2,
            section="2",
            text="Synthetic fixture: firewood fuel wood collection has designated areas and conditions in a forest licence.",
        ),
        Passage(
            id="p3",
            source_id=source.id,
            page=3,
            section="3",
            text="Synthetic fixture: medicinal herbs and grazing livestock are described alongside biodiversity conservation.",
        ),
    ]
    data = {
        "schema_version": 1,
        "sources": [source.model_dump(mode="json")],
        "passages": [p.model_dump(mode="json") for p in passages],
    }
    return Corpus.model_validate({**data, "fingerprint": corpus_fingerprint(data)})
