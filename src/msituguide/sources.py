"""Bounded HTTPS acquisition from an explicit, checksum-pinned source register."""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from msituguide.models import Source
from msituguide.storage import atomic_write

ALLOWED_HOSTS = frozenset({"forestry.go.ke", "www.forestry.go.ke", "new.kenyalaw.org"})
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


def load_sources(path: Path | None = None) -> list[Source]:
    content = (
        path.read_text(encoding="utf-8")
        if path
        else files("msituguide.resources").joinpath("sources.json").read_text(encoding="utf-8")
    )
    sources = [Source.model_validate(item) for item in json.loads(content)]
    if len({source.id for source in sources}) != len(sources):
        raise ValueError("Source IDs must be unique")
    return sources


def validate_download_url(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWED_HOSTS
        or parsed.port not in {None, 443}
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Download URL is not on the approved public HTTPS source list")


def download_source(source: Source, destination: Path, client: httpx.Client) -> str:
    if source.legal_status != "published_reference":
        raise ValueError(f"Refusing to ingest {source.legal_status} source: {source.id}")
    if destination.exists():
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest == source.sha256:
            return "cached"
        raise ValueError(
            f"Cached PDF checksum mismatch for {source.id}; inspect before removing it"
        )

    url = source.url
    for _ in range(4):
        validate_download_url(url)
        with client.stream("GET", url, follow_redirects=False) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("Redirect without a destination")
                url = urljoin(url, location)
                continue
            response.raise_for_status()
            content = bytearray()
            for part in response.iter_bytes(chunk_size=64 * 1024):
                content.extend(part)
                if len(content) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Source exceeds the 25 MiB download limit")
        if not content.startswith(b"%PDF-"):
            raise ValueError(f"Source {source.id} did not return a PDF")
        if hashlib.sha256(content).hexdigest() != source.sha256:
            raise ValueError(
                f"Source {source.id} changed; review it and update its pinned checksum"
            )
        atomic_write(destination, bytes(content))
        return "downloaded"
    raise ValueError("Too many source redirects")
