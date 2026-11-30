"""Atomic, inspectable local storage; no pickle or implicit personal-data logging."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from msituguide.models import Corpus


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    atomic_write(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def corpus_fingerprint(data: dict[str, Any]) -> str:
    payload = {key: value for key, value in data.items() if key != "fingerprint"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load_corpus(path: Path) -> Corpus:
    if not path.exists():
        raise FileNotFoundError("No corpus found. Run `msituguide prepare` first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    corpus = Corpus.model_validate(data)
    if corpus.fingerprint != corpus_fingerprint(data):
        raise ValueError("Corpus fingerprint mismatch; rebuild the index from verified PDFs")
    return corpus
