"""Small, scriptable commands; failures have nonzero exit status and no secret dumps."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from msituguide.config import Settings
from msituguide.evaluation import benchmark, evaluate, load_cases, summarize_review
from msituguide.generation import ModelUnavailable
from msituguide.ingest import prepare_corpus
from msituguide.memory import inference_memory_gb, training_memory_gb
from msituguide.models import Question
from msituguide.policy import DISCLAIMER
from msituguide.research import export_research_training
from msituguide.retrieval import build_embeddings
from msituguide.service import create_guide
from msituguide.sources import load_sources
from msituguide.storage import load_corpus
from msituguide.training import export_training, train_lora
from msituguide.web_export import export_web_data


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="MsituGuide — research-only forestry evidence assistant"
    )
    root.add_argument("--data-dir", type=Path, help="Local corpus/cache directory")
    root.add_argument("--retrieval", choices=["lexical", "hybrid"])
    root.add_argument("--backend", choices=["evidence", "gemma"])
    root.add_argument("--model-id")
    root.add_argument("--model-revision")
    root.add_argument("--adapter-dir", type=Path)
    root.add_argument("--allow-research-adapter", action="store_true", default=None)
    root.add_argument("--quantization", choices=["none", "int8", "int4"])
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("sources", help="Print the pinned source registry")
    prepare = commands.add_parser(
        "prepare", help="Download, hash-check, extract and index official PDFs"
    )
    prepare.add_argument("--sources", type=Path, help="Explicit reviewed replacement registry")
    commands.add_parser("embed", help="Build optional pinned multilingual E5 embeddings")
    web = commands.add_parser(
        "export-web", help="Export public evidence snapshots for the static web app"
    )
    web.add_argument("--output", type=Path, default=Path("web/public"))
    ask = commands.add_parser("ask", help="Answer one question without retaining it")
    ask.add_argument("question")
    ask.add_argument("--language", choices=["en", "sw"], default="en")
    ask.add_argument("--json", action="store_true")
    for name in ["evaluate", "benchmark", "export-training", "export-research-training"]:
        command = commands.add_parser(name)
        command.add_argument(
            "--cases", type=Path, help="Defaults to unreviewed candidate questions"
        )
        command.add_argument(
            "--split",
            choices=["train", "validation", "test", "all"],
            default="all" if name.startswith("export-") else "test",
        )
        command.add_argument("--output", type=Path, default=Path("reports") / name)
    review = commands.add_parser(
        "review-summary", help="Summarize explicitly completed human ratings"
    )
    review.add_argument("path", type=Path)
    train = commands.add_parser("train", help="Train optional LoRA on reviewed exports only")
    train.add_argument("directory", type=Path)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument(
        "--research", action="store_true", help="Unreviewed contract-training experiment only"
    )
    memory = commands.add_parser("memory", help="Course memory estimates in decimal GB")
    memory.add_argument("--params", type=float, default=1e9)
    memory.add_argument("--bytes-per-param", type=float, default=2)
    memory.add_argument("--activation-gb", type=float, default=0)
    commands.add_parser("doctor", help="Inspect configuration without loading/downloading a model")
    return root


def _json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        overrides = {
            key: getattr(args, key)
            for key in [
                "data_dir",
                "retrieval",
                "backend",
                "model_id",
                "model_revision",
                "adapter_dir",
                "allow_research_adapter",
                "quantization",
            ]
            if getattr(args, key) is not None
        }
        settings = Settings.model_validate({**Settings.from_env().model_dump(), **overrides})
        if args.command == "sources":
            _json([source.model_dump(mode="json") for source in load_sources()])
        elif args.command == "prepare":
            corpus = prepare_corpus(load_sources(args.sources), settings.data_dir)
            _json(
                {
                    "sources": len(corpus.sources),
                    "passages": len(corpus.passages),
                    "fingerprint": corpus.fingerprint,
                    "review_status": "pending"
                    if any(s.review_status == "pending" for s in corpus.sources)
                    else "approved",
                }
            )
        elif args.command == "embed":
            _json(
                build_embeddings(
                    load_corpus(settings.corpus_path), settings.data_dir, settings.embedding_model
                )
            )
        elif args.command == "export-web":
            _json(export_web_data(load_corpus(settings.corpus_path), args.output))
        elif args.command == "ask":
            answer = create_guide(settings).answer(
                Question(text=args.question, language=args.language)
            )
            if args.json:
                _json(answer.model_dump(mode="json"))
            else:
                print(DISCLAIMER[answer.language] + "\n\n" + answer.text)
                for citation in answer.citations:
                    print(
                        f"\n[{citation.passage_id}] PDF page {citation.page}, section/rule {citation.section}"
                    )
                    print(citation.quote)
                    print(
                        f"{citation.title}\n{citation.version}\n{citation.url}#page={citation.page}"
                    )
        elif args.command in {
            "evaluate",
            "benchmark",
            "export-training",
            "export-research-training",
        }:
            cases = [
                c for c in load_cases(args.cases) if args.split == "all" or c.split == args.split
            ]
            if not cases:
                raise ValueError("No cases in the selected split")
            operation = {
                "evaluate": evaluate,
                "benchmark": benchmark,
                "export-training": export_training,
                "export-research-training": export_research_training,
            }[args.command]
            result = operation(create_guide(settings), cases, args.output)
            _json({key: value for key, value in result.items() if key != "rows"})
        elif args.command == "train":
            _json(
                train_lora(
                    args.directory,
                    args.output,
                    settings,
                    epochs=args.epochs,
                    research=args.research,
                )
            )
        elif args.command == "review-summary":
            _json(summarize_review(args.path))
        elif args.command == "memory":
            _json(
                {
                    "inference_gb": inference_memory_gb(
                        args.params, args.bytes_per_param, args.activation_gb
                    ),
                    "training_gb": training_memory_gb(
                        args.params, args.bytes_per_param, args.activation_gb
                    ),
                    "note": "Simplified lecture estimate; actual optimizer precision, KV cache, quantization metadata and runtime overhead vary.",
                }
            )
        elif args.command == "doctor":
            _json(
                {
                    "settings": settings.model_dump(mode="json"),
                    "corpus_present": settings.corpus_path.exists(),
                    "optional_modules": {
                        name: importlib.util.find_spec(name) is not None
                        for name in [
                            "torch",
                            "transformers",
                            "sentence_transformers",
                            "faiss",
                            "peft",
                            "streamlit",
                        ]
                    },
                    "model_loaded": False,
                    "credentials_inspected": False,
                }
            )
    except KeyboardInterrupt:
        print("Cancelled; no fabricated result was produced.", file=sys.stderr)
        return 130
    except (
        ValueError,
        OSError,
        RuntimeError,
        ValidationError,
        httpx.HTTPError,
        ModelUnavailable,
    ) as exc:
        # Never print HTTP request headers or token-bearing traceback arguments.
        if isinstance(exc, httpx.HTTPError):
            print(
                "Error: source download failed; check connectivity and the registered public URL.",
                file=sys.stderr,
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
