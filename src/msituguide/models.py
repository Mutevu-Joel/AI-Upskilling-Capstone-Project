"""Validated contracts shared by ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from datetime import date
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Language = Literal["en", "sw"]
Disposition = Literal["answer", "evidence", "clarify", "refer"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(Record):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    title: str
    url: str
    publisher: str
    version: str
    legal_status: Literal["published_reference", "draft", "superseded"]
    review_status: Literal["pending", "approved"] = "pending"
    reviewed_by: str | None = None
    checked_on: date
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    body_start_page: int = Field(ge=1)
    notes: str
    reuse_notes: str

    @field_validator("url")
    @classmethod
    def https_only(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Sources must use public HTTPS URLs without credentials")
        return value

    @model_validator(mode="after")
    def approval_has_reviewer(self) -> Source:
        if self.review_status == "approved" and (
            not self.reviewed_by or not self.reviewed_by.strip()
        ):
            raise ValueError("Approval requires an accountable reviewer")
        return self


class Passage(Record):
    id: str
    source_id: str
    page: int = Field(ge=1)
    section: str
    text: str = Field(min_length=20)


class Corpus(Record):
    schema_version: Literal[1] = 1
    fingerprint: str
    sources: list[Source]
    passages: list[Passage]

    @model_validator(mode="after")
    def references_are_valid(self) -> Corpus:
        source_ids = {source.id for source in self.sources}
        if len(source_ids) != len(self.sources):
            raise ValueError("Duplicate source IDs")
        ids = {passage.id for passage in self.passages}
        if len(ids) != len(self.passages):
            raise ValueError("Duplicate passage IDs")
        if any(p.source_id not in source_ids for p in self.passages):
            raise ValueError("Passage refers to an unknown source")
        return self


class Question(Record):
    text: str = Field(min_length=3, max_length=1500)
    language: Language = "en"

    @field_validator("text", mode="before")
    @classmethod
    def strip_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class SearchHit(Record):
    passage: Passage
    score: float
    method: str


class Citation(Record):
    passage_id: str
    source_id: str
    title: str
    url: str
    page: int
    section: str
    version: str
    review_status: str
    quote: str


class DraftAnswer(Record):
    disposition: Literal["answer", "clarify", "refer"]
    answer: str = Field(min_length=1, max_length=8000)
    passage_ids: list[str] = Field(max_length=5)


class GuidanceItem(Record):
    topic_id: str
    title: str
    text: str
    passage_ids: list[str]
    limited: bool = False


class Answer(Record):
    disposition: Disposition
    text: str
    citations: list[Citation]
    backend: str
    language: Language
    reason: str
    corpus_fingerprint: str
    research_only: bool = True
    guidance: list[GuidanceItem] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    introduction: str | None = None


class RelevantSection(Record):
    source_id: str
    section: str


class EvaluationCase(Record):
    id: str
    scenario_id: str
    split: Literal["train", "validation", "test"]
    language: Language
    question: str = Field(min_length=3, max_length=1500)
    topic: str
    expected_disposition: Literal["answer", "clarify", "refer"]
    relevant_sections: list[RelevantSection]
    reference_notes: str
    reference_answer: str | None = None
    review_status: Literal["pending", "approved"] = "pending"
    reviewed_by: str | None = None

    @model_validator(mode="after")
    def reviewed_answer_is_complete(self) -> EvaluationCase:
        if self.review_status == "approved" and (
            not self.reviewed_by
            or not self.reviewed_by.strip()
            or not self.reference_answer
            or not self.reference_answer.strip()
        ):
            raise ValueError("Approved examples require a reviewer and a reference answer")
        return self
