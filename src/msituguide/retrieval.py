"""Inspectable BM25 baseline and optional multilingual E5/FAISS hybrid retrieval."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from msituguide.models import Corpus, SearchHit
from msituguide.storage import atomic_write, write_json

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "is",
        "in",
        "on",
        "and",
        "or",
        "for",
        "with",
        "can",
        "i",
        "do",
        "does",
        "my",
        "what",
        "how",
        "are",
        "am",
        "it",
        "this",
        "that",
        "be",
        "may",
        "you",
        "your",
        "me",
        "we",
        "na",
        "ya",
        "wa",
        "kwa",
        "ni",
        "je",
        "mimi",
        "yangu",
        "nini",
        "vipi",
        "katika",
        "cha",
        "la",
        "za",
        "huu",
        "hii",
    ]
)
# A transparent fallback, not a translation model or a substitute for bilingual evaluation.
ALIASES: dict[str, tuple[str, ...]] = {
    "graze": ("grazing", "livestock"),
    "grazzing": ("grazing", "livestock"),
    "cut": ("felling", "cutting", "timber"),
    "cutting": ("felling", "timber"),
    "plant": ("planting", "seedlings", "plantation"),
    "planting": ("seedlings", "plantation"),
    "tree": ("trees",),
    "kupanda": ("planting", "seedlings", "plantation"),
    "upandaji": ("planting", "seedlings", "plantation"),
    "miche": ("seedlings", "planting"),
    "kuchunga": ("grazing", "livestock"),
    "kibali": ("licence", "permit"),
    "vibali": ("licence", "permit"),
    "leseni": ("licence", "permit"),
    "kilimo": ("cultivation", "plantation"),
    "kulima": ("cultivation", "plantation"),
    "shamba": ("cultivation", "plot"),
    "kusafirisha": ("transport", "delivery", "origin"),
    "usafirishaji": ("transport", "delivery", "origin"),
    "mbao": ("timber", "wood"),
    "makubaliano": ("agreement", "management"),
    "kujiunga": ("membership", "association"),
    "rufaa": ("appeal", "dispute"),
    "mgogoro": ("dispute",),
    "migogoro": ("dispute",),
    "moto": ("fire",),
    "kuingia": ("enter", "access"),
    "kutembea": ("recreational", "access"),
    "utalii": ("ecotourism", "recreational"),
    "kuvuna": ("harvesting", "produce"),
    "uvuvi": ("fishing",),
    "maji": ("water",),
    "mbegu": ("seeds",),
    "mazingira": ("environment", "conservation"),
    "uhifadhi": ("conservation",),
    "bayoanuai": ("biodiversity",),
    "kuni": ("firewood", "fuel", "wood"),
    "firewood": ("firewood", "fuel", "wood"),
    "malisho": ("grazing",),
    "kulisha": ("grazing",),
    "mifugo": ("livestock", "grazing"),
    "ngombe": ("cattle", "grazing"),
    "nyuki": ("beekeeping", "honey"),
    "asali": ("honey",),
    "mitishamba": ("medicinal", "herbs"),
    "dawa": ("medicinal", "herbs"),
    "cfa": ("community", "forest", "association"),
    "uanachama": ("membership", "association"),
    "chama": ("association",),
    "ruhusa": ("permission", "permit"),
    "msitu": ("forest",),
    "msituni": ("forest",),
    "misitu": ("forests", "forest"),
    "kukata": ("felling", "cutting"),
    "miti": ("trees", "timber"),
    "mkaa": ("charcoal",),
    "ada": ("fees",),
    "mpango": ("plan",),
    "usimamizi": ("management",),
    "mkataba": ("agreement",),
    "haki": ("rights",),
    "wanachama": ("members", "association"),
}


def tokenize(text: str, *, expand: bool = False) -> list[str]:
    tokens = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).lower(), re.UNICODE)
    tokens = [word for word in tokens if word not in STOPWORDS and len(word) > 1]
    if expand:
        tokens.extend(alias for word in tuple(tokens) for alias in ALIASES.get(word, ()))
    return tokens


class BM25:
    def __init__(self, texts: list[str]) -> None:
        self.documents = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.documents]
        self.average_length = sum(self.lengths) / max(len(texts), 1)
        self.frequencies: Counter[str] = Counter()
        for document in self.documents:
            self.frequencies.update(document.keys())

    def search(self, query: str, limit: int = 12) -> list[tuple[int, float]]:
        terms = set(tokenize(query, expand=True))
        count = len(self.documents)
        results: list[tuple[int, float]] = []
        for index, document in enumerate(self.documents):
            score = 0.0
            for term in terms:
                frequency = document.get(term, 0)
                if not frequency:
                    continue
                df = self.frequencies[term]
                idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + 1.5 * (
                    0.25 + 0.75 * self.lengths[index] / max(self.average_length, 1)
                )
                score += idf * frequency * 2.5 / denominator
            if score > 0:
                results.append((index, score))
        return sorted(results, key=lambda item: (-item[1], item[0]))[:limit]


class SemanticIndex:
    def __init__(self, corpus: Corpus, directory: Path, model_id: str) -> None:
        # Set before native libraries initialise, and also configure PyTorch's
        # pool explicitly for callers that have already imported it.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            import faiss
            import numpy as np
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Hybrid retrieval needs `pip install -e '.[ml]'` and `msituguide embed`."
            ) from exc
        # Tiny exact indexes do not benefit from thread pools. This also avoids
        # native OpenMP oversubscription/conflicts with the encoder on Intel macOS.
        faiss.omp_set_num_threads(1)
        torch.set_num_threads(1)
        manifest_path = directory / "embedding-manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("Run `msituguide embed` before selecting hybrid retrieval")
        manifest = json.loads(manifest_path.read_text())
        if manifest["corpus_fingerprint"] != corpus.fingerprint or manifest["model_id"] != model_id:
            raise ValueError(
                "Embedding index is stale or uses a different model; run `msituguide embed`"
            )
        vector_bytes = (directory / "embeddings.npy").read_bytes()
        if hashlib.sha256(vector_bytes).hexdigest() != manifest["sha256"]:
            raise ValueError("Embedding matrix checksum mismatch; rebuild the index")
        vectors = np.load(io.BytesIO(vector_bytes), allow_pickle=False)
        if (
            vectors.ndim != 2
            or len(vectors) != len(corpus.passages)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid embedding matrix")
        self.model: Any = SentenceTransformer(
            model_id,
            revision=manifest["revision"],
            trust_remote_code=False,
            cache_folder=str(directory / "models"),
            model_kwargs={"use_safetensors": True},
        )
        self.index: Any = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors.astype("float32"))

    def search(self, query: str, limit: int = 12) -> list[tuple[int, float]]:
        vector = self.model.encode([f"query: {query}"], normalize_embeddings=True)
        scores, indices = self.index.search(vector.astype("float32"), limit)
        return [
            (int(index), float(score))
            for index, score in zip(indices[0], scores[0], strict=True)
            if index >= 0
        ]


def build_embeddings(corpus: Corpus, directory: Path, model_id: str) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import numpy as np
        import torch
        from huggingface_hub import model_info
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install the optional ML dependencies: pip install -e '.[ml]'") from exc
    torch.set_num_threads(1)
    revision = model_info(model_id).sha
    model = SentenceTransformer(
        model_id,
        revision=revision,
        trust_remote_code=False,
        cache_folder=str(directory / "models"),
        model_kwargs={"use_safetensors": True},
    )
    texts = [f"passage: {passage.text}" for passage in corpus.passages]
    too_long = sum(
        len(model.tokenizer.encode(text, add_special_tokens=True)) > 512 for text in texts
    )
    if too_long:
        raise ValueError(
            f"{too_long} passages exceed E5's token budget; reduce chunk size instead of silently truncating"
        )
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=True)
    buffer = io.BytesIO()
    np.save(buffer, vectors.astype("float32"), allow_pickle=False)
    atomic_write(directory / "embeddings.npy", buffer.getvalue())
    manifest = {
        "model_id": model_id,
        "revision": revision,
        "corpus_fingerprint": corpus.fingerprint,
        "passage_count": len(texts),
        "dimensions": int(vectors.shape[1]),
        "sha256": hashlib.sha256(buffer.getvalue()).hexdigest(),
    }
    write_json(directory / "embedding-manifest.json", manifest)
    return manifest


class Retriever:
    def __init__(self, corpus: Corpus, semantic: SemanticIndex | None = None) -> None:
        self.corpus = corpus
        self.lexical = BM25([p.text for p in corpus.passages])
        self.semantic = semantic

    def search(self, query: str, limit: int = 4) -> list[SearchHit]:
        if not 1 <= limit <= 12:
            raise ValueError("Retrieval limit must be between 1 and 12")
        text = query.casefold()
        source_id = None
        if "harvesting rule" in text or "kanuni za uvunaji" in text:
            source_id = "harvesting-rules-2009"
        elif "participation rule" in text or "kanuni za ushiriki" in text:
            source_id = "participation-rules-2009"
        elif ("2016" in text and ("act" in text or "sheria" in text)) or "forest act" in text:
            source_id = "forest-act-2016"
        section = re.search(r"\b(?:section|rule|kifungu|kanuni)\s+(?:cha\s+|ya\s+)?(\d+)\b", text)
        allowed = {
            i
            for i, p in enumerate(self.corpus.passages)
            if (source_id is None or p.source_id == source_id)
            and (section is None or p.section == section.group(1))
        }
        if not allowed:
            return []
        if source_id and section:
            # Explicit source+provision requests retrieve that provision in page order,
            # including its continuation, not a similarly numbered rule in another PDF.
            return [
                SearchHit(
                    passage=self.corpus.passages[i], score=1.0, method="explicit-source-section"
                )
                for i in sorted(allowed)[:limit]
            ]
        ranking_limit = len(self.corpus.passages) if source_id or section else 16
        lexical = [
            (i, score) for i, score in self.lexical.search(query, ranking_limit) if i in allowed
        ][:16]
        if self.semantic is None:
            return [
                SearchHit(passage=self.corpus.passages[i], score=score, method="bm25+glossary")
                for i, score in lexical[:limit]
            ]
        semantic = [
            (i, score) for i, score in self.semantic.search(query, ranking_limit) if i in allowed
        ][:16]
        scores: dict[int, float] = {}
        for ranking in [lexical, semantic]:
            for rank, (index, _) in enumerate(ranking, 1):
                scores[index] = scores.get(index, 0) + 1 / (60 + rank)
        selected = sorted(scores, key=lambda index: (-scores[index], index))[:limit]
        return [
            SearchHit(passage=self.corpus.passages[i], score=scores[i], method="bm25+e5-rrf")
            for i in selected
        ]
