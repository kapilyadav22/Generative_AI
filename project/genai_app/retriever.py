import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalHashEmbeddings(Embeddings):
    """Lightweight, deterministic character n-gram hashing embedder for offline vector search."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"\s+", " ", text.lower()).strip()
        if not cleaned:
            return vec.tolist()
        # Combine word tokens and 3-char subword n-grams for robust lexical+fuzzy matching
        features = _tokenize(cleaned) + [
            cleaned[i : i + 3] for i in range(max(1, len(cleaned) - 2))
        ]
        for feat in features:
            idx = hash(feat) % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class _BM25Scorer:
    """Self-contained Okapi BM25 scorer over a corpus of Document objects."""

    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(doc.page_content) for doc in documents]
        self.doc_freqs: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            self.doc_freqs.update(set(tokens))
        self.n_docs = len(documents)
        self.avg_len = (
            sum(len(t) for t in self.doc_tokens) / self.n_docs if self.n_docs else 1.0
        )

    def rank(self, query: str) -> List[int]:
        q_tokens = _tokenize(query)
        scores: List[float] = []
        for tokens in self.doc_tokens:
            tf = Counter(tokens)
            doc_len = len(tokens) or 1
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                df = self.doc_freqs.get(qt, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[qt]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_len))
                score += idf * (freq * (self.k1 + 1.0) / denom)
            scores.append(score)
        return sorted(range(self.n_docs), key=lambda i: scores[i], reverse=True)


class HybridRRFRetriever(BaseRetriever):
    """Hybrid Retriever combining BM25 lexical ranking and dense cosine similarity via RRF."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: List[Document]
    embeddings: Embeddings = Field(default_factory=LocalHashEmbeddings)
    k: int = 4
    rrf_k: int = 60
    bm25_weight: float = 0.5
    vector_weight: float = 0.5

    _bm25: Optional[_BM25Scorer] = None
    _doc_matrix: Optional[np.ndarray] = None

    def model_post_init(self, __context) -> None:
        self._bm25 = _BM25Scorer(self.documents)
        if self.documents:
            vectors = self.embeddings.embed_documents(
                [d.page_content for d in self.documents]
            )
            mat = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._doc_matrix = mat / norms
        else:
            self._doc_matrix = np.zeros((0, 1), dtype=np.float32)

    def _vector_rank(self, query: str) -> List[int]:
        if not self.documents or self._doc_matrix is None:
            return []
        q_vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec /= q_norm
        sims = self._doc_matrix @ q_vec
        return sorted(range(len(self.documents)), key=lambda i: float(sims[i]), reverse=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        if not self.documents:
            return []

        lexical_order = self._bm25.rank(query) if self._bm25 else []
        vector_order = self._vector_rank(query)

        rrf_scores: Dict[int, float] = {}
        for rank_idx, doc_idx in enumerate(lexical_order, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + self.bm25_weight / (
                self.rrf_k + rank_idx
            )
        for rank_idx, doc_idx in enumerate(vector_order, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + self.vector_weight / (
                self.rrf_k + rank_idx
            )

        ranked_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)
        return [self.documents[i] for i in ranked_indices[: self.k]]
