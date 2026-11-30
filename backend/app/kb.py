"""Retrieval over the markdown knowledge base with BM25 (no external services needed).

Each `## ` section of each file in data/kb becomes one chunk.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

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
        # light stemming so "refunds"/"refunded"/"returning" match their base forms
        for suffix in ("ing", "ed", "es", "s"):
            if len(t) > len(suffix) + 3 and t.endswith(suffix):
                t = t[: -len(suffix)]
                break
        out.append(t)
    return out


@dataclass
class Chunk:
    id: str
    title: str
    source: str
    text: str
    tokens: list[str] = field(repr=False)


class KnowledgeBase:
    def __init__(self, directory: Path, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        for path in sorted(Path(directory).glob("*.md")):
            self._load(path)
        self.avgdl = sum(len(c.tokens) for c in self.chunks) / max(len(self.chunks), 1)
        df: Counter[str] = Counter()
        for c in self.chunks:
            df.update(set(c.tokens))
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.tf = [Counter(c.tokens) for c in self.chunks]

    def _load(self, path: Path) -> None:
        raw = path.read_text(encoding="utf-8")
        doc_title = next((ln[2:].strip() for ln in raw.splitlines() if ln.startswith("# ")), path.stem)
        sections = re.split(r"^## ", raw, flags=re.M)[1:]
        for i, sec in enumerate(sections):
            heading, _, body = sec.partition("\n")
            body = body.strip()
            title = f"{doc_title} — {heading.strip()}"
            self.chunks.append(
                Chunk(id=f"{path.stem}#{i}", title=title, source=path.name, text=body, tokens=tokenize(title + " " + body))
            )

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = tokenize(query)
        if not q:
            return []
        scored = []
        for idx, chunk in enumerate(self.chunks):
            tf, dl, score = self.tf[idx], len(chunk.tokens), 0.0
            for term in q:
                f = tf.get(term)
                if not f:
                    continue
                score += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"id": c.id, "title": c.title, "source": c.source, "score": round(s, 3), "text": c.text}
            for s, c in scored[:k]
        ]
