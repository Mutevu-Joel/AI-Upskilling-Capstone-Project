"""Reproducible, unreviewed contract-training data; never expert legal gold data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from msituguide.generation import build_prompt
from msituguide.models import DraftAnswer, EvaluationCase, Question
from msituguide.policy import MESSAGES, route_question
from msituguide.service import Guide
from msituguide.storage import atomic_write, write_json

RESEARCH_KIND = "unreviewed_extractive_contract"
WARNING = (
    "Machine-constructed research targets, not expert-approved legal answers or certified "
    "translations. Teaches output format, source quoting and referral behaviour only. "
    "Source currency, legal applicability and bilingual quality remain unverified."
)


def export_research_training(
    guide: Guide, cases: list[EvaluationCase], directory: Path
) -> dict[str, Any]:
    """Keep scenario splits; quote source bytes without inventing legal interpretations."""
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(
            "Research export directory must be empty; existing data is not overwritten"
        )
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate research example IDs")
    scenarios: dict[str, str] = {}
    for case in cases:
        if scenarios.setdefault(case.scenario_id, case.split) != case.split:
            raise ValueError("Research scenario leakage across splits")
    selected = [case for case in cases if case.split != "test"]
    if {case.split for case in selected} != {"train", "validation"}:
        raise ValueError("Separate train and validation scenarios are required")
    sources = {source.id: source for source in guide.corpus.sources}
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for case in selected:
        question = Question(text=case.question, language=case.language)
        route = route_question(case.question)
        hits = guide.retriever.search(case.question, guide.top_k) if not route.disposition else []
        provenance: dict[str, Any] = {"kind": "application_policy_template"}
        if route.disposition:
            target = DraftAnswer.model_validate(
                {
                    "disposition": route.disposition,
                    "answer": MESSAGES[route.reason][case.language],
                    "passage_ids": [],
                }
            )
        elif hits:
            passage = hits[0].passage
            # Clearly mark an incomplete excerpt; do not paraphrase omitted conditions.
            quote = passage.text[:350]
            if len(passage.text) > 350:
                quote = quote.rsplit(" ", 1)[0]
            if case.language == "en":
                answer = (
                    f"Possibly relevant dated English excerpt (incomplete): «{quote}» "
                    "Read the full provision and confirm current applicability. This is not permission."
                )
            else:
                answer = (
                    f"Dondoo ya chanzo cha Kiingereza, ambayo haijakamilika: «{quote}» "
                    "Soma kifungu chote na uthibitishe masharti ya sasa. Hii si tafsiri wala ruhusa."
                )
            target = DraftAnswer(disposition="answer", answer=answer, passage_ids=[passage.id])
            provenance = {
                "kind": "verbatim_incomplete_excerpt",
                "passage_id": passage.id,
                "quote": quote,
                "source_sha256": sources[passage.source_id].sha256,
            }
            assert quote in passage.text and len(target.answer) <= 750
        else:
            target = DraftAnswer(
                disposition="refer",
                answer=MESSAGES["insufficient_evidence"][case.language],
                passage_ids=[],
            )
        rows[case.split].append(
            {
                "id": case.id,
                "scenario_id": case.scenario_id,
                "language": case.language,
                "input": build_prompt(question, hits),
                "output": target.model_dump_json(),
                "target_provenance": provenance,
                "human_approved": False,
            }
        )
    hashes = {}
    for split, values in rows.items():
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values).encode()
        atomic_write(directory / f"{split}.jsonl", data)
        hashes[split] = hashlib.sha256(data).hexdigest()
    manifest = {
        "schema_version": 2,
        "training_kind": RESEARCH_KIND,
        "release_status": "research_only",
        "human_approved": False,
        "reviewed_by": [],
        "warning": WARNING,
        "corpus_fingerprint": guide.corpus.fingerprint,
        "counts": {split: len(values) for split, values in rows.items()},
        "sha256": hashes,
        "test_included": False,
        "source_review": {source.id: source.review_status for source in guide.corpus.sources},
        "held_out_scenarios": sorted({case.scenario_id for case in cases if case.split == "test"}),
    }
    write_json(directory / "manifest.json", manifest)
    return manifest
