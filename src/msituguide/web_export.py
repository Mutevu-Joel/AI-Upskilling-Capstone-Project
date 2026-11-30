"""Export public legislative passages and shared policy for the browser-only demo."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from msituguide import policy
from msituguide.guidance import load_guidance
from msituguide.models import Corpus
from msituguide.retrieval import ALIASES, STOPWORDS
from msituguide.storage import write_json


def export_web_data(corpus: Corpus, directory: Path) -> dict[str, Any]:
    """Contains no user questions, model weights, credentials or private training files."""
    write_json(directory / "corpus.json", corpus.model_dump(mode="json"))
    write_json(directory / "guidance.json", load_guidance().model_dump(mode="json"))
    write_json(
        directory / "policy.json",
        {
            "disclaimer": policy.DISCLAIMER,
            "messages": policy.MESSAGES,
            "stopwords": sorted(STOPWORDS),
            "aliases": ALIASES,
            "domain_words": sorted(policy.DOMAIN_WORDS),
            "patterns": {
                name: getattr(policy, name).pattern
                for name in [
                    "UNSAFE",
                    "OUTSIDE_EXPERTISE",
                    "CURRENT",
                    "PERSONAL_PERMISSION",
                    "ACTIVITY",
                    "DEFINITIONS",
                ]
            },
            "ambiguous": [
                "forest",
                "msitu",
                "help with forest",
                "msaada wa msitu",
                "medicinal herbs",
                "forest rights",
                "haki za msitu",
            ],
        },
    )
    manifest = {
        "schema_version": 1,
        "corpus_fingerprint": corpus.fingerprint,
        "source_count": len(corpus.sources),
        "passage_count": len(corpus.passages),
        "sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ["corpus.json", "policy.json", "guidance.json"]
        },
        "engine": "browser_bm25_with_source_anchored_guidance",
        "privacy": "Queries are processed in the browser, not sent to a model or application server.",
        "warning": "Dated source snapshots pending expert review; not legal advice or permission.",
    }
    write_json(directory / "manifest.json", manifest)
    return manifest
