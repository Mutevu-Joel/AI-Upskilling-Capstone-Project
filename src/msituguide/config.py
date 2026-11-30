"""Explicit configuration; importing this module never downloads models or documents."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field

from msituguide.models import Record


class Settings(Record):
    data_dir: Path = Path(".msituguide")
    retrieval: Literal["lexical", "hybrid"] = "lexical"
    backend: Literal["evidence", "gemma"] = "evidence"
    model_id: str = "google/gemma-3-1b-it"
    model_revision: str = "main"
    adapter_dir: Path | None = None
    allow_research_adapter: bool = False
    embedding_model: str = "intfloat/multilingual-e5-small"
    quantization: Literal["none", "int8", "int4"] = "none"
    max_new_tokens: int = Field(default=384, ge=32, le=1024)
    max_input_tokens: int = Field(default=4096, ge=512, le=8192)
    top_k: int = Field(default=4, ge=1, le=5)

    @classmethod
    def from_env(cls) -> Settings:
        mapping = {
            "data_dir": "MSITUGUIDE_DATA_DIR",
            "retrieval": "MSITUGUIDE_RETRIEVAL",
            "backend": "MSITUGUIDE_BACKEND",
            "model_id": "MSITUGUIDE_MODEL_ID",
            "model_revision": "MSITUGUIDE_MODEL_REVISION",
            "adapter_dir": "MSITUGUIDE_ADAPTER_DIR",
            "allow_research_adapter": "MSITUGUIDE_ALLOW_RESEARCH_ADAPTER",
            "embedding_model": "MSITUGUIDE_EMBEDDING_MODEL",
            "quantization": "MSITUGUIDE_QUANTIZATION",
        }
        return cls.model_validate(
            {key: os.environ[env] for key, env in mapping.items() if env in os.environ}
        )

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus.json"
