"""Grounded response orchestration with independently constructed citations."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import ValidationError

from msituguide.config import Settings
from msituguide.generation import GemmaGenerator, Generator
from msituguide.guidance import guidance_text, load_guidance, source_guidance
from msituguide.models import (
    Answer,
    Citation,
    Corpus,
    DraftAnswer,
    GuidanceItem,
    Question,
    SearchHit,
)
from msituguide.policy import AUTHORIZATION, MESSAGES, route_question
from msituguide.retrieval import Retriever, SemanticIndex, tokenize
from msituguide.storage import load_corpus


class Guide:
    def __init__(
        self,
        corpus: Corpus,
        retriever: Retriever,
        generator: Generator | None = None,
        *,
        top_k: int = 4,
    ) -> None:
        self.corpus = corpus
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.sources = {source.id: source for source in corpus.sources}

    def _result(
        self,
        question: Question,
        disposition: str,
        reason: str,
        *,
        text: str | None = None,
        hits: list[SearchHit] | None = None,
        guidance: list[GuidanceItem] | None = None,
        introduction: str | None = None,
    ) -> Answer:
        citations = []
        for hit in hits or []:
            passage = hit.passage
            source = self.sources[passage.source_id]
            citations.append(
                Citation(
                    passage_id=passage.id,
                    source_id=source.id,
                    title=source.title,
                    url=source.url,
                    page=passage.page,
                    section=passage.section,
                    version=source.version,
                    review_status=source.review_status,
                    quote=passage.text,
                )
            )
        return Answer.model_validate(
            {
                "disposition": disposition,
                "text": text if text is not None else MESSAGES[reason][question.language],
                "citations": citations,
                "backend": "source-guidance"
                if guidance
                else "gemma"
                if self.generator is not None
                else "evidence",
                "language": question.language,
                "reason": reason,
                "corpus_fingerprint": self.corpus.fingerprint,
                "guidance": guidance or [],
                "next_steps": load_guidance().next_steps[question.language] if guidance else [],
                "introduction": introduction,
            }
        )

    def answer(self, question: Question) -> Answer:
        route = route_question(question.text)
        anchored_hits: list[SearchHit] = []
        # Unsafe/out-of-scope requests never gain an answer via topic matching.
        if route.reason in {"retrieve", "local_confirmation"}:
            guidance, anchored_hits = source_guidance(self.corpus, question.text, question.language)
            limited = any(item.limited for item in guidance)
            if guidance and (self.generator is None or route.disposition is not None or limited):
                introduction = load_guidance().scope[question.language]
                text = guidance_text(guidance, question.language)
                if route.disposition is not None:
                    prefix = MESSAGES[route.reason][question.language]
                    introduction = prefix + "\n\n" + introduction
                    text = prefix + "\n\n" + text
                return self._result(
                    question,
                    route.disposition or ("refer" if limited else "answer"),
                    route.reason
                    if route.disposition
                    else "insufficient_evidence"
                    if limited
                    else "source_guidance",
                    text=text,
                    hits=anchored_hits,
                    guidance=guidance,
                    introduction=introduction,
                )
        if route.disposition is not None:
            return self._result(question, route.disposition, route.reason)
        hits = anchored_hits[: self.top_k] or self.retriever.search(question.text, self.top_k)
        # Lexical overlap is only a minimum sanity check, never a confidence/entailment score.
        terms = set(tokenize(question.text, expand=True))
        if not hits or (
            not anchored_hits
            and not any(len(terms.intersection(tokenize(hit.passage.text))) >= 2 for hit in hits)
        ):
            return self._result(question, "refer", "insufficient_evidence")
        if self.generator is None:
            return self._result(question, "evidence", "evidence_only", hits=hits)
        raw = self.generator.complete(question, hits)
        try:
            draft = DraftAnswer.model_validate_json(raw)
        except ValidationError:
            return self._result(question, "refer", "invalid_generation", hits=hits)
        allowed = {hit.passage.id: hit for hit in hits}
        ids = draft.passage_ids
        invalid = (
            any(passage_id not in allowed for passage_id in ids)
            or len(set(ids)) != len(ids)
            or (draft.disposition == "answer" and not ids)
            or AUTHORIZATION.search(draft.answer)
            or re.search(r"https?://|\]\(", draft.answer)
        )
        if invalid:
            return self._result(question, "refer", "invalid_generation", hits=hits)
        # ID validity cannot establish that the answer is entailed: human review remains required.
        return self._result(
            question,
            draft.disposition,
            "generated",
            text=draft.answer,
            hits=[allowed[passage_id] for passage_id in ids],
        )


def create_guide(settings: Settings) -> Guide:
    corpus = load_corpus(settings.corpus_path)
    if settings.adapter_dir is not None:
        manifest = json.loads((settings.adapter_dir.parent / "experiment.json").read_text())
        if (
            manifest.get("training_kind") == "unreviewed_extractive_contract"
            and not settings.allow_research_adapter
        ):
            raise ValueError(
                "This adapter is unreviewed research; explicitly enable research adapters"
            )
        for name, checksum in manifest.get("adapter_sha256", {}).items():
            if name != Path(name).name:
                raise ValueError("Invalid adapter artifact filename")
            if hashlib.sha256((settings.adapter_dir / name).read_bytes()).hexdigest() != checksum:
                raise ValueError("Adapter artifact checksum mismatch")
        if manifest["data"]["corpus_fingerprint"] != corpus.fingerprint:
            raise ValueError(
                "Adapter was trained against a different corpus; review/re-evaluate it first"
            )
        if manifest["base_model"] != settings.model_id:
            raise ValueError("Adapter base model does not match the configured model")
        revision = manifest["base_revision"]
        if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Adapter is missing a pinned base-model revision")
        if settings.model_revision not in {"main", revision}:
            raise ValueError("Adapter base revision does not match the configured revision")
        settings = Settings.model_validate({**settings.model_dump(), "model_revision": revision})
    semantic = (
        SemanticIndex(corpus, settings.data_dir, settings.embedding_model)
        if settings.retrieval == "hybrid"
        else None
    )
    generator = GemmaGenerator(settings) if settings.backend == "gemma" else None
    return Guide(corpus, Retriever(corpus, semantic), generator, top_k=settings.top_k)
