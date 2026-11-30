"""Source-anchored explanations for everyday questions, not permit decisions.

One bilingual catalogue is used by Python and exported to the browser. Every
summary requires all its exact source/page/provision anchors in the pinned
corpus. A changed or incomplete corpus cannot silently inherit these claims.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from importlib.resources import files

from pydantic import Field

from msituguide.models import Corpus, GuidanceItem, Language, Record, SearchHit


class EvidenceAnchor(Record):
    source_id: str
    section: str
    page: int = Field(ge=1)
    contains: list[str] = Field(min_length=1)


class GuidanceTopic(Record):
    id: str
    pattern: str
    context_required: bool = False
    limited: bool = False
    title: dict[Language, str]
    summary: dict[Language, str]
    evidence: list[EvidenceAnchor] = Field(min_length=1)


class GuidanceCatalog(Record):
    schema_version: int
    corpus_fingerprint: str
    review_status: str
    context_pattern: str
    authorship: str
    scope: dict[Language, str]
    next_steps: dict[Language, list[str]]
    topics: list[GuidanceTopic]


@lru_cache(maxsize=1)
def load_guidance() -> GuidanceCatalog:
    data = json.loads(files("msituguide.resources").joinpath("guidance.json").read_text())
    catalog = GuidanceCatalog.model_validate(data)
    for topic in catalog.topics:
        re.compile(topic.pattern, re.I)
    return catalog


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'")


def matched_topics(text: str) -> list[GuidanceTopic]:
    # An explicit provision request must keep its requested document/section.
    if re.search(r"\b(section|rule|kifungu|kanuni)\s+(?:cha\s+|ya\s+)?\d+\b", text, re.I):
        return []
    text = normalize(text)
    catalog = load_guidance()
    in_context = re.search(catalog.context_pattern, text, re.I)
    return [
        topic
        for topic in catalog.topics
        if (not topic.context_required or in_context) and re.search(topic.pattern, text, re.I)
    ]


def source_guidance(
    corpus: Corpus, text: str, language: Language
) -> tuple[list[GuidanceItem], list[SearchHit]]:
    catalog = load_guidance()
    if corpus.fingerprint != catalog.corpus_fingerprint:
        return [], []
    items = []
    hits: dict[str, SearchHit] = {}
    for topic in matched_topics(text):
        selected = []
        for anchor in topic.evidence:
            passage = next(
                (
                    passage
                    for passage in corpus.passages
                    if passage.source_id == anchor.source_id
                    and passage.section == anchor.section
                    and passage.page == anchor.page
                    and all(normalize(term) in normalize(passage.text) for term in anchor.contains)
                ),
                None,
            )
            if passage is None:
                break
            selected.append(passage)
        else:
            items.append(
                GuidanceItem(
                    topic_id=topic.id,
                    title=topic.title[language],
                    text=topic.summary[language],
                    passage_ids=list(dict.fromkeys(passage.id for passage in selected)),
                    limited=topic.limited,
                )
            )
            for passage in selected:
                hits[passage.id] = SearchHit(
                    passage=passage, score=1.0, method="source-anchored-guidance"
                )
    return items, list(hits.values())


def guidance_text(items: list[GuidanceItem], language: Language) -> str:
    catalog = load_guidance()
    return "\n\n".join([catalog.scope[language], *(f"{item.title}\n{item.text}" for item in items)])
