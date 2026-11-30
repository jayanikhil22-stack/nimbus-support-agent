"""Knowledge base: heading-aware chunking -> Gemini embeddings -> embedded Qdrant, with BM25 fallback.

Chunking
  * Each markdown file has front matter (`title`, `tiers`). Every `## ` section is a natural unit
    (one policy each), so a section becomes one chunk.
  * Sections longer than MAX_CHARS are split at sentence boundaries with a one-sentence overlap, so a
    rule that spans the cut stays retrievable from both halves.
  * The text that gets embedded is prefixed with a breadcrumb ("Doc title > Section") so short chunks
    keep their context ("Refund policy" alone is ambiguous; "Plans and billing > Refund policy" isn't).
  * Each chunk carries its `tiers` payload; queries are filtered to `all` + the customer's tier, so a
    Pro customer never gets the Enterprise answer for "what's my API rate limit".

Vectors are cached in data/kb_index.json keyed by a hash of the embedded text, so deploys and restarts
don't re-embed unchanged chunks. If embeddings are unavailable (no key, quota, outage) retrieval falls
back to BM25 over the same chunks and says so in the trace.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("kb")

MAX_CHARS = 700
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
COLLECTION = "support_policies"

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be but by can do does for from how i if in is it its me my of on or our so that the "
    "their them then there these this to was we what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOP:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if len(t) > len(suffix) + 3 and t.endswith(suffix):
                t = t[: -len(suffix)]
                break
        out.append(t)
    return out


@dataclass
class Chunk:
    id: str  # "<file stem>#<section index>[.<part>]"
    point_id: int
    doc_title: str
    section: str
    tiers: list[str]
    text: str
    source: str
    tokens: list[str] = field(repr=False, default_factory=list)

    @property
    def title(self) -> str:
        return f"{self.doc_title} — {self.section}"

    @property
    def embed_text(self) -> str:
        return f"{self.doc_title} > {self.section}\n{self.text}"

    @property
    def hash(self) -> str:
        return hashlib.sha1(f"{EMBED_MODEL}:{EMBED_DIM}:{self.embed_text}".encode()).hexdigest()


def _front_matter(raw: str) -> tuple[dict[str, Any], str]:
    meta: dict[str, Any] = {}
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        for line in fm.strip().splitlines():
            key, _, value = line.partition(":")
            value = value.strip()
            if value.startswith("["):
                meta[key.strip()] = [v.strip() for v in value.strip("[]").split(",") if v.strip()]
            else:
                meta[key.strip()] = value
        return meta, body
    return meta, raw


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts, cur = [], []
    for s in sentences:
        if cur and len(" ".join(cur + [s])) > MAX_CHARS:
            parts.append(" ".join(cur))
            cur = [cur[-1]]  # one-sentence overlap
        cur.append(s)
    if cur:
        parts.append(" ".join(cur))
    return parts


def load_chunks(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(directory).glob("*.md")):
        meta, body = _front_matter(path.read_text(encoding="utf-8"))
        doc_title = meta.get("title") or path.stem
        tiers = meta.get("tiers") or ["all"]
        for i, sec in enumerate(re.split(r"^## ", body, flags=re.M)[1:]):
            heading, _, text = sec.partition("\n")
            parts = _split_long(" ".join(text.split()))
            for j, part in enumerate(parts):
                cid = f"{path.stem}#{i}" + (f".{j}" if len(parts) > 1 else "")
                c = Chunk(
                    id=cid, point_id=len(chunks) + 1, doc_title=doc_title, section=heading.strip(),
                    tiers=tiers, text=part, source=path.name,
                )
                c.tokens = tokenize(c.embed_text)
                chunks.append(c)
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.avgdl = sum(len(c.tokens) for c in chunks) / max(len(chunks), 1)
        df: Counter[str] = Counter()
        for c in chunks:
            df.update(set(c.tokens))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.tf = [Counter(c.tokens) for c in chunks]

    def search(self, query: str, allowed: set[int], k: int) -> list[tuple[float, Chunk]]:
        q = tokenize(query)
        scored = []
        for idx, c in enumerate(self.chunks):
            if c.point_id not in allowed:
                continue
            tf, dl, s = self.tf[idx], len(c.tokens), 0.0
            for term in q:
                f = tf.get(term)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]


class GeminiEmbedder:
    def __init__(self, api_key: str, timeout_s: float = 8.0):
        from google import genai
        from google.genai import types

        self.types = types
        self.timeout_s = timeout_s
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000), retry_options=types.HttpRetryOptions(attempts=2)),
        )
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 50):
            r = self.client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts[i : i + 50],
                config=self.types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=EMBED_DIM),
            )
            out.extend(e.values for e in r.embeddings)
        return out

    async def embed_query(self, text: str) -> list[float]:
        key = text.strip().lower()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        r = await asyncio.wait_for(
            self.client.aio.models.embed_content(
                model=EMBED_MODEL,
                contents=[text],
                config=self.types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=EMBED_DIM),
            ),
            timeout=self.timeout_s,
        )
        vec = r.embeddings[0].values
        self._cache[key] = vec
        if len(self._cache) > 512:
            self._cache.popitem(last=False)
        return vec


class KnowledgeBase:
    def __init__(self, directory: Path, embedder: GeminiEmbedder | None, index_path: Path,
                 min_score: float, high_score: float):
        self.chunks = load_chunks(directory)
        self.bm25 = BM25(self.chunks)
        self.embedder = embedder
        self.index_path = index_path
        self.min_score, self.high_score = min_score, high_score
        self.qdrant = None
        self.vector_error: str | None = None
        if embedder is None:
            self.vector_error = "no embedding API key (BM25 only)"
        else:
            try:
                self._build_vector_index()
            except Exception as e:  # degrade to BM25 rather than failing startup
                self.vector_error = f"{type(e).__name__}: {e}"[:300]
                log.warning("vector index unavailable, using BM25: %s", self.vector_error)

    @property
    def mode(self) -> str:
        return "vector" if self.qdrant is not None else "bm25"

    def _build_vector_index(self) -> None:
        from qdrant_client import QdrantClient, models

        cache: dict[str, list[float]] = {}
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if data.get("model") == EMBED_MODEL and data.get("dim") == EMBED_DIM:
                cache = data.get("vectors", {})
        missing = [c for c in self.chunks if c.hash not in cache]
        if missing:
            log.info("embedding %d new/changed chunks", len(missing))
            for c, vec in zip(missing, self.embedder.embed_documents([c.embed_text for c in missing])):
                cache[c.hash] = [round(v, 6) for v in vec]
            keep = {c.hash for c in self.chunks}
            self.index_path.write_text(
                json.dumps({"model": EMBED_MODEL, "dim": EMBED_DIM, "vectors": {h: v for h, v in cache.items() if h in keep}}),
                encoding="utf-8",
            )
        client = QdrantClient(":memory:")
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE))
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=c.point_id,
                    vector=cache[c.hash],
                    payload={"chunk_id": c.id, "tiers": c.tiers},
                )
                for c in self.chunks
            ],
        )
        self.qdrant = client
        self._by_point = {c.point_id: c for c in self.chunks}

    def _allowed_tiers(self, tier: str | None) -> list[str]:
        # Unverified: every doc (general questions about any plan are fine). Verified: shared docs + own tier only.
        return ["all", tier] if tier else ["all", "starter", "pro", "enterprise"]

    async def search(self, query: str, tier: str | None = None, k: int = 3) -> dict[str, Any]:
        tiers = self._allowed_tiers(tier)
        result: dict[str, Any] = {"query": query, "tiers": tiers, "method": self.mode, "fallback_reason": self.vector_error}
        hits: list[tuple[float, Chunk]] = []
        if self.qdrant is not None:
            try:
                from qdrant_client import models

                vec = await self.embedder.embed_query(query)
                res = self.qdrant.query_points(
                    COLLECTION, query=vec, limit=k, with_payload=True,
                    query_filter=models.Filter(must=[models.FieldCondition(key="tiers", match=models.MatchAny(any=tiers))]),
                )
                hits = [(p.score, self._by_point[p.id]) for p in res.points]
            except Exception as e:  # embedding API down / rate limited: degrade to keyword search for this query
                result["method"] = "bm25"
                result["fallback_reason"] = f"embedding failed: {type(e).__name__}"
        if result["method"] == "bm25":
            allowed = {c.point_id for c in self.chunks if set(c.tiers) & set(tiers)}
            hits = self.bm25.search(query, allowed, k)

        top = hits[0][0] if hits else 0.0
        if result["method"] == "vector":
            min_s, high_s = self.min_score, self.high_score
        else:  # BM25 scores aren't on a 0..1 scale
            min_s, high_s = 2.0, 5.0
        result["confidence"] = round(top, 3)
        result["confidence_label"] = "high" if top >= high_s else "medium" if top >= min_s else "low"
        result["threshold"] = min_s
        result["docs"] = [
            {
                "id": c.id, "title": c.title, "source": c.source, "tiers": c.tiers, "score": round(s, 3),
                "text": c.text, "used": s >= min_s,
            }
            for s, c in hits
        ]
        return result
