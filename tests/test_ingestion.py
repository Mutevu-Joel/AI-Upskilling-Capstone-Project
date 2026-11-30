import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from msituguide import sources
from msituguide.ingest import chunk_page, extract_passages, normalize_text
from msituguide.models import Corpus, Source
from msituguide.sources import download_source, load_sources, validate_download_url
from msituguide.storage import load_corpus, write_json


def test_pinned_registry_is_explicit_and_unreviewed():
    registry = load_sources()
    assert len(registry) == 3
    assert all(s.review_status == "pending" for s in registry)
    assert "discrepancy" in registry[0].version
    assert all(s.legal_status == "published_reference" for s in registry)


@pytest.mark.parametrize(
    "url",
    [
        "http://forestry.go.ke/a",
        "https://127.0.0.1/a",
        "https://forestry.go.ke.evil.test/a",
        "https://forestry.go.ke:8443/a",
        "https://user:secret@forestry.go.ke/a",
        "file:///etc/passwd",
    ],
)
def test_download_url_blocks_unapproved_targets(url):
    with pytest.raises(ValueError):
        validate_download_url(url)


def test_download_hash_and_cache(source, tmp_path):
    data = b"%PDF-1.4 synthetic unit test bytes"
    pinned = source.model_copy(update={"sha256": hashlib.sha256(data).hexdigest()})
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=data))
    ) as client:
        path = tmp_path / "raw.pdf"
        assert download_source(pinned, path, client) == "downloaded"
        assert download_source(pinned, path, client) == "cached"
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Cached PDF checksum mismatch"):
            download_source(pinned, path, client)


@pytest.mark.parametrize("data", [b"<html>not a PDF</html>", b"%PDF-1.4 changed source"])
def test_bad_download_does_not_replace_source(source, tmp_path, data):
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=data))
    ) as client:
        path = tmp_path / "raw.pdf"
        with pytest.raises(ValueError):
            download_source(source, path, client)
        assert not path.exists()


def test_redirects_cannot_escape_allowlist(source, tmp_path):
    calls = []

    def respond(request):
        calls.append(str(request.url))
        return httpx.Response(
            302, headers={"location": "https://169.254.169.254/latest/meta-data/"}
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
        pytest.raises(ValueError, match="approved"),
    ):
        download_source(source, tmp_path / "raw.pdf", client)
    assert len(calls) == 1


def test_download_limit(source, tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "MAX_DOWNLOAD_BYTES", 10)
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, content=b"%PDF-" + b"x" * 11)
            )
        ) as client,
        pytest.raises(ValueError, match="limit"),
    ):
        download_source(source, tmp_path / "raw.pdf", client)


def test_drafts_and_superseded_sources_are_excluded(source, tmp_path):
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(500))) as client:
        for status in ["draft", "superseded"]:
            with pytest.raises(ValueError, match="Refusing"):
                download_source(
                    source.model_copy(update={"legal_status": status}), tmp_path / "a.pdf", client
                )


def test_chunking_preserves_sections_unicode_and_stable_ids():
    text = (
        "Heading\n49. Forest obligations\nDo not remove trees.\n50. Miti na nyuki: masharti. "
        + "word " * 40
    )
    chunks, last = chunk_page(text, "test", 8, max_words=20, overlap=4)
    assert last == "50"
    assert {p.section for p in chunks} == {"49", "50"}
    assert chunks == chunk_page(text, "test", 8, max_words=20, overlap=4)[0]
    assert "Do not remove trees." in chunks[0].text
    assert "nyuki" in " ".join(p.text for p in chunks)
    assert all(p.page == 8 and len(p.text.split()) <= 20 for p in chunks)
    assert normalize_text("SWAHILI e\u0301\n  not  permitted") == "SWAHILI é not permitted"
    with pytest.raises(ValueError):
        chunk_page(text, "test", 1, max_words=20, overlap=20)


def test_pdf_extraction_skips_cover_and_keeps_cross_page_section(source, tmp_path, monkeypatch):
    data = b"%PDF-fixture"
    pinned = source.model_copy(
        update={"sha256": hashlib.sha256(data).hexdigest(), "body_start_page": 2}
    )
    path = tmp_path / "fixture.pdf"
    path.write_bytes(data)
    pages = [
        "Cover contents should not be indexed",
        "49. Honey and association agreement " * 3,
        "Continued conditions regarding forest conservation and biodiversity.",
    ]
    reader = SimpleNamespace(
        is_encrypted=False, pages=[SimpleNamespace(extract_text=lambda t=t: t) for t in pages]
    )
    monkeypatch.setattr("msituguide.ingest.PdfReader", lambda _: reader)
    chunks = extract_passages(path, pinned)
    assert [p.page for p in chunks] == [2, 3]
    assert all(p.section == "49" for p in chunks)
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        extract_passages(path, pinned)


def test_corpus_detects_tampering(corpus, tmp_path):
    path = tmp_path / "corpus.json"
    write_json(path, corpus.model_dump(mode="json"))
    assert load_corpus(path) == corpus
    data = json.loads(path.read_text())
    data["passages"][0]["text"] = "Altered synthetic text that is not in the pinned corpus."
    write_json(path, data)
    with pytest.raises(ValueError, match="fingerprint|checksum"):
        load_corpus(path)


def test_review_and_reference_validation(source, corpus):
    with pytest.raises(ValidationError, match="reviewer"):
        Source.model_validate({**source.model_dump(), "review_status": "approved"})
    with pytest.raises(ValidationError, match="Duplicate passage"):
        Corpus.model_validate({**corpus.model_dump(), "passages": corpus.passages * 2})
    with pytest.raises(ValidationError, match="unknown source"):
        Corpus.model_validate({**corpus.model_dump(), "sources": []})
