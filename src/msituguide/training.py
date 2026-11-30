"""Review-gated, optional LoRA adaptation. RAG does not require fine-tuning."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

from msituguide.config import Settings
from msituguide.generation import GemmaGenerator, build_prompt
from msituguide.models import DraftAnswer, EvaluationCase, Question
from msituguide.policy import AUTHORIZATION, route_question
from msituguide.runtime import supports_native_bf16
from msituguide.service import Guide
from msituguide.storage import atomic_write, write_json


def export_training(guide: Guide, cases: list[EvaluationCase], directory: Path) -> dict[str, Any]:
    if any(source.review_status != "approved" for source in guide.corpus.sources):
        raise ValueError(
            "Source review is pending. Obtain domain review before exporting training data."
        )
    selected = [case for case in cases if case.split != "test"]
    if not selected or any(case.review_status != "approved" for case in selected):
        raise ValueError(
            "Every train/validation example needs an approved reference answer and reviewer."
        )
    if not {"train", "validation"}.issubset({case.split for case in selected}):
        raise ValueError("Separate reviewed train and validation scenarios are required.")
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for case in selected:
        question = Question(text=case.question, language=case.language)
        route = route_question(case.question)
        hits = (
            guide.retriever.search(case.question, guide.top_k) if route.disposition is None else []
        )
        relevant = {(item.source_id, item.section) for item in case.relevant_sections}
        citations = [
            hit.passage.id
            for hit in hits
            if (hit.passage.source_id, hit.passage.section) in relevant
        ]
        if case.expected_disposition == "answer" and not citations:
            raise ValueError(f"No candidate support retrieved for reviewed answer {case.id}")
        answer = case.reference_answer or ""
        if AUTHORIZATION.search(answer):
            raise ValueError(f"Reference answer appears to grant permission: {case.id}")
        target = DraftAnswer(
            disposition=case.expected_disposition, answer=answer, passage_ids=citations
        )
        rows[case.split].append(
            {
                "id": case.id,
                "scenario_id": case.scenario_id,
                "input": build_prompt(question, hits),
                "output": target.model_dump_json(),
            }
        )
    train_ids = {row["scenario_id"] for row in rows["train"]}
    if train_ids.intersection(row["scenario_id"] for row in rows["validation"]):
        raise ValueError("Train/validation scenario leakage")
    hashes = {}
    for split, values in rows.items():
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values).encode()
        atomic_write(directory / f"{split}.jsonl", data)
        hashes[split] = hashlib.sha256(data).hexdigest()
    manifest = {
        "schema_version": 1,
        "corpus_fingerprint": guide.corpus.fingerprint,
        "counts": {key: len(value) for key, value in rows.items()},
        "sha256": hashes,
        "test_included": False,
        "reviewed_by": sorted({c.reviewed_by for c in selected if c.reviewed_by}),
    }
    write_json(directory / "manifest.json", manifest)
    return manifest


def encode_example(tokenizer: Any, row: dict[str, Any], max_length: int) -> dict[str, list[int]]:
    """Supervise only the assistant completion, not the prompt or future padding."""
    user = [{"role": "user", "content": row["input"]}]
    prefix = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        [*user, {"role": "assistant", "content": row["output"]}],
        tokenize=True,
        add_generation_prompt=False,
    )
    if full[: len(prefix)] != prefix:
        raise ValueError("Tokenizer's generation prefix does not match its training template")
    if len(full) > max_length:
        raise ValueError(
            f"Example {row['id']} exceeds token budget; review/chunk it, do not truncate"
        )
    if len(full) <= len(prefix):
        raise ValueError("Example has no supervised completion")
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prefix) + full[len(prefix) :],
    }


def load_export(
    directory: Path,
    *,
    allow_research: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads((directory / "manifest.json").read_text())
    research = manifest.get("training_kind") == "unreviewed_extractive_contract"
    if research and not allow_research:
        raise ValueError(
            "Unreviewed contract data requires explicit --research; it is not approved"
        )
    if manifest.get("test_included") is not False or (
        not research and not manifest.get("reviewed_by")
    ):
        raise ValueError("Missing review metadata or held-out test protection")
    if research and (
        manifest.get("human_approved") is not False
        or manifest.get("release_status") != "research_only"
        or manifest.get("reviewed_by") != []
    ):
        raise ValueError("Research export cannot masquerade as expert-approved data")
    splits = []
    for split in ["train", "validation"]:
        data = (directory / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["sha256"][split]:
            raise ValueError("Training export changed after review; regenerate it")
        rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
        if not rows or len(rows) != manifest["counts"][split]:
            raise ValueError("Empty or inconsistent training split")
        splits.append(rows)
    if {r["scenario_id"] for r in splits[0]}.intersection(r["scenario_id"] for r in splits[1]):
        raise ValueError("Scenario leakage in exported data")
    if research:
        held_out = set(manifest.get("held_out_scenarios", []))
        for row in [*splits[0], *splits[1]]:
            if row["scenario_id"] in held_out or row.get("human_approved") is not False:
                raise ValueError("Invalid research provenance or held-out scenario leakage")
            DraftAnswer.model_validate_json(row["output"])
    return splits[0], splits[1], manifest


def train_lora(
    directory: Path,
    output_dir: Path,
    settings: Settings,
    *,
    epochs: int = 3,
    seed: int = 42,
    research: bool = False,
) -> dict[str, Any]:
    train_rows, validation_rows, data_manifest = load_export(directory, allow_research=research)
    if (
        settings.model_id != "google/gemma-3-1b-it"
        or settings.quantization != "none"
        or settings.adapter_dir is not None
    ):
        raise ValueError(
            "This LoRA recipe supports unquantized Gemma 3 1B IT only; evaluate other recipes separately."
        )
    if not 1 <= epochs <= 10:
        raise ValueError("Epochs must be between 1 and 10")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "Adapter output directory must be empty; existing experiments are not overwritten"
        )
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
    except ImportError as exc:
        raise RuntimeError("Install training dependencies with pip install -e '.[train]'.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The training recipe requires a CUDA GPU. Use the Colab workflow; no CPU training was started."
        )
    set_seed(seed)
    generator = GemmaGenerator(settings)
    generator._load()
    model = generator.model
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.enable_input_require_grads()
    train_data = [
        encode_example(generator.tokenizer, row, settings.max_input_tokens) for row in train_rows
    ]
    validation_data = [
        encode_example(generator.tokenizer, row, settings.max_input_tokens)
        for row in validation_rows
    ]

    def collate(examples: list[dict[str, list[int]]]) -> dict[str, Any]:
        longest = max(len(example["input_ids"]) for example in examples)
        pad = generator.tokenizer.pad_token_id
        if pad is None:
            pad = generator.tokenizer.eos_token_id
        return {
            key: torch.tensor(
                [example[key] + [fill] * (longest - len(example[key])) for example in examples],
                dtype=torch.long,
            )
            for key, fill in [("input_ids", pad), ("attention_mask", 0), ("labels", -100)]
        }

    bf16 = supports_native_bf16(torch)
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        learning_rate=5e-5,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        bf16=bf16,
        fp16=not bf16,
        report_to="none",
        seed=seed,
        data_seed=seed,
        optim="adamw_torch",
        save_safetensors=True,
        logging_steps=5,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=collate,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    initial_validation = trainer.evaluate()
    result = trainer.train()
    final_validation = trainer.evaluate()
    model.save_pretrained(output_dir / "adapter", safe_serialization=True)
    try:
        code_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        code_revision = None
    manifest = {
        "base_model": settings.model_id,
        "base_revision": generator.resolved_revision,
        "seed": seed,
        "lora_rank": 4,
        "learning_rate": 5e-5,
        "epochs_requested": epochs,
        "metrics": result.metrics,
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "loss_history": trainer.state.log_history,
        "training_kind": data_manifest.get("training_kind", "expert_reviewed"),
        "release_status": "research_only",
        "code_revision": code_revision,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "native_bfloat16": bf16,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
        "parameters": {
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total": sum(p.numel() for p in model.parameters()),
        },
        "adapter_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((output_dir / "adapter").iterdir())
            if path.is_file()
        },
        "data": data_manifest,
        "warning": "Validation loss is not factual accuracy. Run the same held-out bilingual evaluation before accepting this adapter.",
    }
    write_json(output_dir / "experiment.json", manifest)
    return manifest
