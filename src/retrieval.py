"""Hybrid retrieval: TF-IDF (lexical) + signed hashing embeddings (dense-ish).

The hashing embedding is NOT a learned semantic model: tokens (and bigrams)
are hashed into a fixed-width signed vector, so it captures token overlap in
a compressed space, with hash collisions as noise. It is included to show the
hybrid plumbing honestly; a real system would swap in a trained encoder at
exactly this interface (``embed(text) -> unit vector``).
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

from .corpus import Document

_TOKEN = re.compile(r"[a-z0-9]+")
MAX_DIM = 8192
MAX_K = 1000
MAX_DOCS = 100_000
MAX_DOC_CHARS = 200_000
MAX_QUERY_CHARS = 10_000
MODES = ("tfidf", "hashing", "hybrid")


def _validate_dim(dim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= MAX_DIM:
        raise ValueError(f"dim must be an int in [1, {MAX_DIM}]")
    return dim


def _validate_k(k: int, name: str = "k") -> int:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"{name} must be an int in [1, {MAX_K}]")
    return k


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be a string of at most {MAX_QUERY_CHARS} chars")
    return query


def _validate_docs(docs: list) -> list:
    docs = list(docs)
    if not docs:
        raise ValueError("corpus must contain at least one document")
    if len(docs) > MAX_DOCS:
        raise ValueError(f"too many documents (limit {MAX_DOCS})")
    for d in docs:
        if len(d.title) + len(d.text) > MAX_DOC_CHARS:
            raise ValueError(f"document too large (limit {MAX_DOC_CHARS} chars)")
    return docs


STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "how", "with", "when", "are", "is"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class TfidfIndex:
    """Sublinear TF, smoothed IDF, L2-normalised rows; cosine via dot product."""

    def __init__(self, docs: list[Document]):
        self.docs = _validate_docs(docs)
        tokenised = [tokenize(f"{d.title} {d.text}") for d in docs]
        df: Counter[str] = Counter()
        for toks in tokenised:
            df.update(set(toks))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0
                             for t in sorted(df)], dtype=np.float64)
        self.matrix = np.vstack([self._vectorise(toks) for toks in tokenised])

    def _vectorise(self, toks: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        for tok, count in Counter(toks).items():
            if tok in self.vocab:
                vec[self.vocab[tok]] = (1.0 + math.log(count)) * self.idf[self.vocab[tok]]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def scores(self, query: str) -> np.ndarray:
        _validate_query(query)
        return self.matrix @ self._vectorise(tokenize(query))


class HashingEmbedder:
    """Signed feature hashing over unigrams + adjacent bigrams."""

    def __init__(self, dim: int = 256):
        self.dim = _validate_dim(dim)

    def embed(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or len(text) > MAX_DOC_CHARS:
            raise ValueError(f"text must be a string of at most {MAX_DOC_CHARS} chars")
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        vec = np.zeros(self.dim)
        for feat in feats:
            digest = hashlib.md5(feat.encode(), usedforsecurity=False).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


class HybridSearcher:
    def __init__(self, docs: list[Document], alpha: float = 0.6, dim: int = 256):
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be finite and in [0, 1]")
        self.docs = _validate_docs(docs)
        self.alpha = alpha
        self.tfidf = TfidfIndex(self.docs)
        self.embedder = HashingEmbedder(dim)
        self.doc_embeddings = np.vstack(
            [self.embedder.embed(f"{d.title} {d.text}") for d in self.docs])

    def component_scores(self, query: str) -> dict[str, np.ndarray]:
        _validate_query(query)
        lexical = self.tfidf.scores(query)
        dense = np.clip(self.doc_embeddings @ self.embedder.embed(query), 0.0, None)
        return {"tfidf": lexical, "hashing": dense,
                "hybrid": self.alpha * lexical + (1 - self.alpha) * dense}

    def search(self, query: str, k: int = 10, mode: str = "hybrid") -> list[tuple[Document, float]]:
        k = _validate_k(k)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        scores = self.component_scores(query)[mode]
        order = np.argsort(-scores)[:k]
        return [(self.docs[i], float(scores[i])) for i in order]

    def rerank(self, query: str, candidates: list[tuple[Document, float]],
               k: int = 10) -> list[tuple[Document, float]]:
        """Cross-feature reranking of a candidate pool.

        Features a first-stage retriever cannot use cheaply per pair:
        query-term coverage, title overlap, and exact-phrase presence.
        """
        k = _validate_k(k)
        _validate_query(query)
        if len(candidates) > MAX_K:
            raise ValueError(f"candidate pool too large (limit {MAX_K})")
        q_terms = set(tokenize(query))
        rescored = []
        for doc, base in candidates:
            doc_terms = set(tokenize(doc.text))
            title_terms = set(tokenize(doc.title))
            coverage = len(q_terms & doc_terms) / len(q_terms) if q_terms else 0.0
            title_overlap = len(q_terms & title_terms) / len(q_terms) if q_terms else 0.0
            phrase = 1.0 if query.lower() in f"{doc.title} {doc.text}".lower() else 0.0
            score = base + 0.30 * coverage + 0.20 * title_overlap + 0.10 * phrase
            rescored.append((doc, score))
        return sorted(rescored, key=lambda x: -x[1])[:k]

    def search_reranked(self, query: str, k: int = 10, pool: int = 30):
        k = _validate_k(k)
        pool = _validate_k(pool, "pool")
        if pool < k:
            raise ValueError("pool must be >= k")
        return self.rerank(query, self.search(query, k=pool, mode="hybrid"), k=k)
