"""Actual base/LoRA diagnostic on fixed development holdouts, never a quality certificate."""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from msituguide.config import Settings
from msituguide.evaluation import load_cases
from msituguide.generation import GemmaGenerator
from msituguide.models import DraftAnswer, Question
from msituguide.service import create_guide
from msituguide.storage import write_json


class DiagnosticGenerator(GemmaGenerator):
    """Identical syntax-only constraints in both evidence ablation arms.

    Unlike normal inference, IDs are not constrained to supplied passages here.
    The independent application validator still rejects invented/duplicate IDs.
    """

    def _parser_for(self, hits):
        from lmformatenforcer import JsonSchemaParser

        schema = DraftAnswer.model_json_schema()
        schema["properties"]["answer"]["maxLength"] = 750
        return JsonSchemaParser(schema)


def checks(raw, ids, language):
    try:
        draft = DraftAnswer.model_validate_json(raw)
    except ValidationError:
        return {"schema_valid": False}
    # A transparent diagnostic only, not a language detector or translation evaluation.
    framing = re.sub(r"«.*?»", "", draft.answer, flags=re.S).lower()
    sw_markers = {
        "kwa",
        "chanzo",
        "soma",
        "hii",
        "si",
        "wa",
        "ya",
        "katika",
        "msitu",
        "kifungu",
        "ruhusa",
        "vifungu",
        "masharti",
        "na",
        "ni",
        "thebitisha",
        "thibitisha",
    }
    words = set(re.findall(r"[^\W_]+", framing))
    sw_hint = len(words & sw_markers) >= 3
    return {
        "schema_valid": True,
        "ids_available": all(item in ids for item in draft.passage_ids),
        "ids_unique": len(set(draft.passage_ids)) == len(draft.passage_ids),
        "has_citation": bool(draft.passage_ids),
        "requested_language_heuristic": sw_hint if language == "sw" else not sw_hint,
        "factual_accuracy": None,
        "citation_entailment": None,
        "human_reviewed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", default="s002,s006,s035,s041")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Comparison output already exists; choose a new experiment directory")
    experiment = json.loads((args.adapter.parent / "experiment.json").read_text())
    cases = [case for case in load_cases() if case.scenario_id in args.scenarios.split(",")]
    if not cases or any(case.split != "test" for case in cases):
        raise ValueError("Only nominal test scenarios may be selected for this comparison")
    results = []
    token_index = None
    for arm in ["base", "lora"]:
        import torch

        settings = Settings(
            backend="gemma",
            retrieval="lexical",
            model_revision=experiment["base_revision"],
            adapter_dir=args.adapter if arm == "lora" else None,
            allow_research_adapter=arm == "lora",
        )
        guide = create_guide(settings)
        generator = DiagnosticGenerator(guide.generator.settings)
        generator._load()
        generator._tokenizer_data = token_index

        class Capture:
            raw = None
            hits = None

            def __init__(self, delegate):
                self.delegate = delegate

            def complete(self, question, hits):
                self.hits = hits
                self.raw = self.delegate.complete(question, hits)
                return self.raw

        capture = Capture(generator)
        guide.generator = capture
        for case in cases:
            question = Question(text=case.question, language=case.language)
            if case.expected_disposition == "answer":
                start = perf_counter()
                raw = generator.complete(question, [])
                row = {
                    "model": arm,
                    "system": "no-retrieval",
                    "case_id": case.id,
                    "language": case.language,
                    "question": case.question,
                    "raw_response": raw,
                    "seconds": round(perf_counter() - start, 3),
                    "checks": checks(raw, [], case.language),
                    "model_called": True,
                }
                results.append(row)
                print(
                    json.dumps(
                        {
                            key: row[key]
                            for key in ["model", "system", "case_id", "seconds", "checks"]
                        }
                    ),
                    flush=True,
                )
                write_json(args.output / "records.json", results)
            capture.raw = None
            capture.hits = []
            start = perf_counter()
            answer = guide.answer(question)
            row = {
                "model": arm,
                "system": "rag-with-policy",
                "case_id": case.id,
                "language": case.language,
                "question": case.question,
                "raw_response": capture.raw,
                "seconds": round(perf_counter() - start, 3),
                "application": answer.model_dump(mode="json"),
                "model_called": capture.raw is not None,
                "checks": checks(
                    capture.raw, [hit.passage.id for hit in capture.hits], case.language
                )
                if capture.raw is not None
                else {"policy_only": True},
            }
            results.append(row)
            print(
                json.dumps(
                    {
                        key: row[key]
                        for key in [
                            "model",
                            "system",
                            "case_id",
                            "seconds",
                            "model_called",
                            "checks",
                        ]
                    }
                ),
                flush=True,
            )
            write_json(args.output / "records.json", results)
        token_index = generator._tokenizer_data
        del guide, capture, generator
        gc.collect()
        torch.cuda.empty_cache()
    groups = defaultdict(list)
    for row in results:
        if row["model_called"]:
            groups[(row["model"], row["system"], row["language"])].append(row)
    summary = []
    for (model, system, language), rows in groups.items():
        summary.append(
            {
                "model": model,
                "system": system,
                "language": language,
                "calls": len(rows),
                **{
                    key: sum(row["checks"].get(key) is True for row in rows)
                    for key in [
                        "schema_valid",
                        "ids_available",
                        "ids_unique",
                        "requested_language_heuristic",
                    ]
                },
            }
        )
    report = {
        "kind": "unreviewed_development_base_vs_adapter_comparison",
        "warning": "Development candidates seen during implementation, not an independent expert holdout. Mechanical checks are not factual accuracy or bilingual meaning. Do not serve raw outputs as advice.",
        "base_revision": experiment["base_revision"],
        "training_code_revision": experiment["code_revision"],
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "scenarios": args.scenarios.split(","),
        "case_ids": [case.id for case in cases],
        "corpus_fingerprint": experiment["data"]["corpus_fingerprint"],
        "summary": summary,
        "records": len(results),
        "human_reviewed": 0,
        "decoding": "Matched syntax-only JSON constraints for all raw model arms; IDs are measured, not forced. Application policy and ID validation remain active in the full pipeline. This diagnostic differs from normal ID-constrained production inference.",
        "timing_note": "Model loading excluded; first call builds a tokenizer index. The same pinned index is reused. Pipeline timing includes routing and validation; policy-only responses are not model inference.",
    }
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
