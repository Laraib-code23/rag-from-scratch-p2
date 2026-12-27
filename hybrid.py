import re
from collections import Counter
import math
import numpy as np


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized = [_tokenize(d) for d in docs]
        self.n_docs = len(self.tokenized)
        self.doc_lens = [len(t) for t in self.tokenized]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

        df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for tokens in self.tokenized:
            tf = Counter(tokens)
            self.tfs.append(tf)
            for term in tf:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for i, tf in enumerate(self.tfs):
            dl = self.doc_lens[i] or 1
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            s = 0.0
            for term in q_tokens:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                s += idf * (f * (self.k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores


def top_k_rrf(
    query: str,
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    bm25: BM25Index,
    k: int = 5,
    rrf_k: int = 60,
) -> list[tuple[float, int]]:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    doc_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12
    vec_scores = (doc_vecs / doc_norms) @ q
    vec_order = np.argsort(vec_scores)[::-1]

    bm25_scores = bm25.scores(query)
    bm25_order = np.argsort(bm25_scores)[::-1]

    rrf: dict[int, float] = {}
    for rank, idx in enumerate(vec_order, start=1):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_order, start=1):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
    return [(score, idx) for idx, score in ranked]