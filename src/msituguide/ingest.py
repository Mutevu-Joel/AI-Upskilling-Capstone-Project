"""PDF extraction with stable page/section citations and a reproducible corpus manifest."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import httpx
from pypdf import PdfReader

from msituguide.models import Corpus, Passage, Source
from msituguide.sources import download_source
from msituguide.storage import corpus_fingerprint, write_json

SECTION = re.compile(r"^\s*(\d{1,3})\.\s+\S")


def normalize_text(text: str) -> str:
    """Preserve Unicode, punctuation, negation, quantities, and statutory wording."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def chunk_page(
    text: str,
    source_id: str,
    page: int,
    previous_section: str = "preamble",
    *,
    max_words: int = 220,
    overlap: int = 40,
) -> tuple[list[Passage], str]:
    if max_words <= 0 or overlap < 0 or overlap >= max_words:
        raise ValueError("Chunk size must be positive and larger than overlap")
    sections: list[tuple[str, list[str]]] = []
    current = previous_section
    lines: list[str] = []
    for line in text.splitlines():
        match = SECTION.match(line)
        if match:
            if lines:
                sections.append((current, lines))
            current, lines = match.group(1), []
        lines.append(line)
    if lines:
        sections.append((current, lines))

    passages: list[Passage] = []
    for section, section_lines in sections:
        words = normalize_text(" ".join(section_lines)).split()
        for offset in range(0, len(words), max_words - overlap):
            content = " ".join(words[offset : offset + max_words])
            if len(content) < 40:
                continue
            digest = hashlib.sha256(content.encode()).hexdigest()[:12]
            passages.append(
                Passage(
                    id=f"{source_id}-p{page:03d}-s{section}-{offset:04d}-{digest}",
                    source_id=source_id,
                    page=page,
                    section=section,
                    text=content,
                )
            )
            if offset + max_words >= len(words):
                break
    return passages, current


def extract_passages(path: Path, source: Source) -> list[Passage]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != source.sha256:
        raise ValueError(f"PDF checksum mismatch: {source.id}")
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs require manual preparation")
    if len(reader.pages) > 1000 or source.body_start_page > len(reader.pages):
        raise ValueError("Unexpected PDF page count or body start page")
    passages: list[Passage] = []
    section = "preamble"
    for number, page in enumerate(reader.pages, start=1):
        if number < source.body_start_page:
            continue  # Deliberately exclude cover, copyright, and contents pages.
        text = page.extract_text() or ""
        if len(normalize_text(text)) < 40:
            continue
        chunks, section = chunk_page(text, source.id, number, section)
        passages.extend(chunks)
    if not passages:
        raise ValueError(
            f"No usable PDF text in {source.id}; OCR and manual verification are needed"
        )
    return passages


def prepare_corpus(sources: list[Source], data_dir: Path) -> Corpus:
    """A failed download/extraction leaves the previous corpus intact."""
    if not sources:
        raise ValueError("At least one published source is required")
    passages: list[Passage] = []
    with httpx.Client(timeout=httpx.Timeout(45, connect=15), trust_env=False) as client:
        for source in sources:
            path = data_dir / "raw" / f"{source.id}.pdf"
            download_source(source, path, client)
            passages.extend(extract_passages(path, source))
    payload = {
        "schema_version": 1,
        "sources": [source.model_dump(mode="json") for source in sources],
        "passages": [passage.model_dump(mode="json") for passage in passages],
    }
    corpus = Corpus.model_validate({**payload, "fingerprint": corpus_fingerprint(payload)})
    write_json(data_dir / "corpus.json", corpus.model_dump(mode="json"))
    return corpus
