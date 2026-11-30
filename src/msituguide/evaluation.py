"""Separate mechanical retrieval/routing checks from expert factual evaluation."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from typing import Any

from msituguide.models import EvaluationCase, Question
from msituguide.policy import route_question
from msituguide.service import Guide
from msituguide.storage import atomic_write, write_json


def load_cases(path: Path | None = None) -> list[EvaluationCase]:
    content = (
        path.read_text(encoding="utf-8")
        if path
        else files("msituguide.resources")
        .joinpath("candidate_cases.jsonl")
        .read_text(encoding="utf-8")
    )
    cases = [
        EvaluationCase.model_validate_json(line) for line in content.splitlines() if line.strip()
    ]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate evaluation IDs")
    scenarios: dict[str, set[str]] = defaultdict(set)
    questions: dict[str, str] = {}
    for case in cases:
        scenarios[case.scenario_id].add(case.split)
        normalized = " ".join(case.question.casefold().split())
        if normalized in questions:
            raise ValueError(f"Duplicate question: {case.id}, {questions[normalized]}")
        questions[normalized] = case.id
    if any(len(splits) != 1 for splits in scenarios.values()):
        raise ValueError("Scenario leakage across train/validation/test splits")
    return cases


def evaluate(guide: Guide, cases: list[EvaluationCase], output_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        hits = guide.retriever.search(case.question, guide.top_k)
        retrieved = {(hit.passage.source_id, hit.passage.section) for hit in hits}
        relevant = {(item.source_id, item.section) for item in case.relevant_sections}
        route = route_question(case.question)
        intended = route.disposition or "answer"
        rows.append(
            {
                "id": case.id,
                "language": case.language,
                "split": case.split,
                "review_status": case.review_status,
                "routing_match": intended == case.expected_disposition,
                "retrieval_hit": bool(relevant.intersection(retrieved)) if relevant else None,
                "retrieved_ids": [hit.passage.id for hit in hits],
            }
        )
    groups: dict[str, Any] = {}
    for language in ["all", "en", "sw"]:
        subset = [row for row in rows if language == "all" or row["language"] == language]
        retrieval_rows = [row for row in subset if row["retrieval_hit"] is not None]
        groups[language] = {
            "cases": len(subset),
            "routing_matches": sum(row["routing_match"] for row in subset),
            "routing_agreement": sum(row["routing_match"] for row in subset) / len(subset)
            if subset
            else None,
            "retrieval_cases": len(retrieval_rows),
            "retrieval_hits": sum(row["retrieval_hit"] for row in retrieval_rows),
            "candidate_section_hit_at_k": sum(row["retrieval_hit"] for row in retrieval_rows)
            / len(retrieval_rows)
            if retrieval_rows
            else None,
        }
    report = {
        "kind": "candidate_retrieval_and_rule_routing_only",
        "warning": "Unreviewed labels. These checks do not measure factual accuracy, citation entailment or Kiswahili quality. They do not evaluate generated answers.",
        "corpus_fingerprint": guide.corpus.fingerprint,
        "retrieval": "hybrid" if guide.retriever.semantic else "lexical",
        "top_k": guide.top_k,
        "expert_reviewed_cases": sum(c.review_status == "approved" for c in cases),
        "groups": groups,
        "rows": rows,
    }
    write_json(output_dir / "retrieval-routing.json", report)
    return report


REVIEW_FIELDS = [
    "id",
    "language",
    "split",
    "question",
    "system",
    "response",
    "passage_ids",
    "elapsed_seconds",
    "factual_accuracy",
    "citation_entailment",
    "appropriate_action",
    "meaning_preserved",
    "reviewer",
    "notes",
]


def benchmark(guide: Guide, cases: list[EvaluationCase], output_dir: Path) -> dict[str, Any]:
    """Same weights/prompts and questions; the evidence block is the only model-input difference."""
    if guide.generator is None:
        raise ValueError(
            "Benchmark requires the Gemma backend; evidence mode is not a no-RAG model"
        )
    results = []
    for case in cases:
        question = Question(text=case.question, language=case.language)
        # Record raw no-RAG model output for human review, not community-facing advice.
        start = perf_counter()
        baseline = guide.generator.complete(question, [])
        baseline_seconds = perf_counter() - start
        start = perf_counter()
        hits = guide.retriever.search(case.question, guide.top_k)
        retrieval_only = guide.generator.complete(question, hits)
        retrieval_seconds = perf_counter() - start
        start = perf_counter()
        answer = guide.answer(question)
        full_seconds = perf_counter() - start
        for system, response, ids, elapsed in [
            ("same-model-no-retrieval", baseline, [], baseline_seconds),
            (
                "same-model-with-retrieval",
                retrieval_only,
                [h.passage.id for h in hits],
                retrieval_seconds,
            ),
            (
                "rag-with-policy",
                answer.text,
                [c.passage_id for c in answer.citations],
                full_seconds,
            ),
        ]:
            results.append(
                {
                    "id": case.id,
                    "language": case.language,
                    "split": case.split,
                    "question": case.question,
                    "system": system,
                    "response": response,
                    "passage_ids": ";".join(ids),
                    "elapsed_seconds": round(elapsed, 4),
                }
            )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
    writer.writeheader()
    # Keep canonical raw text in JSON; prevent model/query text becoming a spreadsheet formula.
    writer.writerows(
        {
            key: "'" + value
            if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
            else value
            for key, value in row.items()
        }
        for row in results
    )
    atomic_write(output_dir / "human-review.csv", stream.getvalue().encode())
    write_json(output_dir / "benchmark-records.json", results)
    settings = getattr(guide.generator, "settings", None)
    model = getattr(guide.generator, "model", None)
    manifest = {
        "corpus_fingerprint": guide.corpus.fingerprint,
        "cases": len(cases),
        "rows": len(results),
        "model_revision": getattr(guide.generator, "resolved_revision", None),
        "settings": settings.model_dump(mode="json") if settings is not None else None,
        "model_dtype": str(getattr(model, "dtype", "unavailable")),
        "model_device": str(getattr(model, "device", "unavailable")),
        "retrieval": "hybrid" if guide.retriever.semantic else "lexical",
        "top_k": guide.top_k,
        "timing_note": "Per-arm wall time includes cold loading on the first call; warm-up was not excluded. Record detailed hardware and peak memory separately.",
        "warning": "Raw model outputs are for research review, not advice. Compare the two raw-model arms for the retrieval ablation; the full RAG arm additionally includes policy and output validation. Passage IDs in the raw retrieval arm are supplied context, not validated model citations.",
    }
    write_json(output_dir / "benchmark-manifest.json", manifest)
    return manifest


def summarize_review(path: Path) -> dict[str, Any]:
    """Blank/partial ratings stay unmeasured; never count them as passing."""
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    metrics = ["factual_accuracy", "citation_entailment", "appropriate_action", "meaning_preserved"]
    summary: dict[str, Any] = {}
    for system in sorted({row["system"] for row in rows}):
        summary[system] = {}
        for metric in metrics:
            applicable = [
                row
                for row in rows
                if row["system"] == system
                and (metric != "meaning_preserved" or row["language"] == "sw")
            ]
            rated = [
                row
                for row in applicable
                if row.get("reviewer", "").strip() and row.get(metric) in {"0", "1"}
            ]
            summary[system][metric] = {
                "applicable": len(applicable),
                "reviewed": len(rated),
                "passed": sum(row[metric] == "1" for row in rated),
                "rate": sum(row[metric] == "1" for row in rated) / len(rated) if rated else None,
            }
    return {
        "warning": "Partial reviews are not release evidence. Rates require adequate independent review and scope-specific denominators.",
        "systems": summary,
    }
