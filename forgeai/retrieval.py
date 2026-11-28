"""Hybrid BM25 + TF-IDF cosine retriever with deterministic scoring."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.schemas import DocumentChunk, RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
    }
)


def normalize_stem(tok: str) -> str:
    """Pure-Python morphological normalizer preserving silent 'e' (surcharges -> surcharge)."""
    w = tok.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for suffix in ("ation", "ment", "ing", "ed"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            base = w[: -len(suffix)]
            if suffix == "ing" and len(base) >= 3 and base[-1] == base[-2]:
                base = base[:-1]
            return base
    return w


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization preserving compound IDs, sub-tokens, and stems."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if any(sep in tok for sep in ("-", "_", ".")):
            for part in re.split(r"[-_.]+", tok):
                if part and part != tok:
                    expanded.append(part)
                    stem_p = normalize_stem(part)
                    if stem_p != part:
                        expanded.append(stem_p)
        else:
            stem_t = normalize_stem(tok)
            if stem_t != tok:
                expanded.append(stem_t)
    filtered = [t for t in expanded if t not in _STOPWORDS and len(t) > 1]
    return filtered or expanded


def _min_max_norm(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    max_v = float(np.max(scores))
    min_v = float(np.min(scores))
    if max_v <= 0.0:
        return np.zeros_like(scores, dtype=float)
    if math.isclose(max_v, min_v):
        return np.ones_like(scores, dtype=float) if max_v > 0 else np.zeros_like(scores, dtype=float)
    return (scores - min_v) / (max_v - min_v)


class HybridRetriever:
    """Offline deterministic hybrid retriever fusing BM25Okapi and TF-IDF cosine similarity."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        hybrid_weight: float = 0.55,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.hybrid_weight = max(0.0, min(1.0, hybrid_weight))
        self.k1 = k1
        self.b = b

        self._tokenized_docs = [tokenize(f"{c.source} {c.text}") for c in chunks]
        self._doc_freqs: Counter[str] = Counter()
        self._doc_tfs: list[Counter[str]] = []
        for doc_tokens in self._tokenized_docs:
            tf = Counter(doc_tokens)
            self._doc_tfs.append(tf)
            for term in tf:
                self._doc_freqs[term] += 1

        self._num_docs = len(chunks)
        self._avgdl = (
            sum(len(d) for d in self._tokenized_docs) / self._num_docs if self._num_docs else 1.0
        )

        if self._num_docs > 0:
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-_.]*\b",
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(
                [f"{c.source} {c.text}" for c in chunks]
            )
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        if self._num_docs == 0 or not query_tokens:
            return np.zeros(self._num_docs, dtype=float)
        scores = np.zeros(self._num_docs, dtype=float)
        for term in query_tokens:
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._doc_tfs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = len(self._tokenized_docs[idx]) or 1
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def _tfidf_scores(self, query: str) -> np.ndarray:
        if self._num_docs == 0 or self._vectorizer is None or self._tfidf_matrix is None:
            return np.zeros(self._num_docs, dtype=float)
        q_vec = self._vectorizer.transform([query])
        return cosine_similarity(q_vec, self._tfidf_matrix).ravel()

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retrieve top_k chunks sorted deterministically by fused score."""
        if not self.chunks or not query.strip():
            return []

        q_tokens = tokenize(query)
        raw_bm25 = self._bm25_scores(q_tokens)
        raw_tfidf = self._tfidf_scores(query)

        norm_bm25 = _min_max_norm(raw_bm25)
        norm_tfidf = _min_max_norm(raw_tfidf)
        fused = self.hybrid_weight * norm_bm25 + (1.0 - self.hybrid_weight) * norm_tfidf

        # Tie-break deterministically by chunk index
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: (-float(fused[i]), -float(raw_tfidf[i]), i),
        )[:top_k]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            if float(raw_bm25[idx]) <= 0.0 and float(raw_tfidf[idx]) <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=round(float(fused[idx]), 4),
                    bm25_score=round(float(raw_bm25[idx]), 4),
                    tfidf_score=round(float(raw_tfidf[idx]), 4),
                )
            )
        return results
