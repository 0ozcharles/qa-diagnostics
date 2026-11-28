"""混合检索：BM25 + 稠密向量 + RRF 融合 + Cross-encoder 精排。

设计要点（面试可讲）：
- BM25 自己实现（约 40 行），不依赖第三方库，参数 k1 / b 可解释。
- 分词同时处理英文标识符和中文：
  `trust_env` 既保留整体，也拆成 `trust`、`env`；中文走 jieba 搜索模式。
  语料是英文文档、问题是中文时，BM25 实际只能靠问题里的 API 名、参数名命中。
- RRF：score(d) = Σ 1 / (k + rank_i(d))，k 默认 60。
  只用名次、不用原始分数，避免 BM25 分数（无上界）和余弦相似度（-1~1）尺度不一致。
- Rerank 只对融合后的前 N 个候选做 Cross-encoder 打分：
  Cross-encoder 要把 query 和每个文档拼在一起过一遍模型，成本随候选数线性增长。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np


METHODS = (
    "dense",
    "bm25",
    "hybrid",
    "dense_rerank",
    "hybrid_rerank",
)

RERANK_MODEL_ID = "BAAI/bge-reranker-v2-m3"

# 只去掉极常见的英文虚词；技术词一律保留。
EN_STOPWORDS = frozenset(
    """
    a an and are as at be by can do does for from has have how i if in into
    is it its of on or so such that the their them then there these this to
    use used using was we what when where which will with you your
    """.split()
)

_ASCII_TOKEN = re.compile(r"[A-Za-z0-9_]+(?:[.\-][A-Za-z0-9_]+)*")
_CJK_SPAN = re.compile(r"[一-鿿]+")

try:  # jieba 是可选依赖：没有中文语料时可以不装。
    import jieba

    jieba.setLogLevel(60)
    _HAS_JIEBA = True
except ImportError:  # pragma: no cover - 取决于运行环境
    _HAS_JIEBA = False


def tokenize(text: str) -> list[str]:
    """把中英混合文本切成 BM25 词项。"""
    tokens: list[str] = []

    for match in _ASCII_TOKEN.finditer(text):
        raw = match.group(0).lower()
        parts = [p for p in re.split(r"[._\-]", raw) if p]

        if raw not in EN_STOPWORDS and len(raw) > 1:
            tokens.append(raw)
        # 标识符额外拆出子词，例如 max_keepalive_connections → max / keepalive / connections
        if len(parts) > 1:
            tokens.extend(
                p for p in parts if p not in EN_STOPWORDS and len(p) > 1
            )

    for span in _CJK_SPAN.findall(text):
        if _HAS_JIEBA:
            tokens.extend(
                word for word in jieba.lcut_for_search(span) if len(word) > 1
            )
        else:
            # 没有 jieba 时退化为二元组，保证中文仍能参与匹配。
            tokens.extend(span[i:i + 2] for i in range(len(span) - 1))

    return tokens


class BM25:
    """Okapi BM25。

    score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))
    IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
    """

    def __init__(self, documents: Sequence[Sequence[str]], k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(doc) for doc in documents]
        self.lengths = np.array([len(doc) for doc in documents], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(documents) else 0.0

        df = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        self.df = dict(df)

        n = len(documents)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def informative_terms(self, query_tokens: Iterable[str], max_df_ratio: float = 1.0) -> list[str]:
        """去掉在大多数文档里都出现的词，例如本语料中几乎每段都有的 httpx。"""
        n = len(self.term_freqs)
        return sorted({
            t for t in query_tokens
            if t in self.df and self.df[t] / n <= max_df_ratio
        })

    def scores(self, query_tokens: Iterable[str], max_df_ratio: float = 1.0) -> np.ndarray:
        result = np.zeros(len(self.term_freqs), dtype=float)
        if not self.avgdl:
            return result

        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)

        for term in self.informative_terms(query_tokens, max_df_ratio):
            idf = self.idf[term]
            tf = np.array([doc.get(term, 0) for doc in self.term_freqs], dtype=float)
            result += idf * tf * (self.k1 + 1) / (tf + norm)

        return result


def rrf_fuse(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：score(d) = Σ w_i / (k + rank_i(d))。

    rankings 中每个列表是按相关度排好的文档下标；weights 默认全为 1。
    """
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights 与 rankings 数量不一致")
    fused: dict[int, float] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + weight / (k + rank)
    # 分数相同时按下标排序，保证结果可复现。
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def chunk_text_for_matching(chunk: dict) -> str:
    """与稠密索引保持一致：标题 + 正文。"""
    return f"{chunk['section']}\n\n{chunk['text']}"


@dataclass
class HybridRetriever:
    """统一入口：同一份语料上切换 dense / bm25 / hybrid / *_rerank。"""

    chunks: list[dict]
    dense_vectors: np.ndarray
    encode_query: Callable[[str], np.ndarray]
    reranker: object | None = None
    candidate_depth: int = 20
    rrf_k: int = 60
    bm25_weight: float = 1.0
    # 1.0 表示不过滤；0.5 表示忽略出现在一半以上片段中的查询词。
    bm25_max_df_ratio: float = 1.0
    _bm25: BM25 = field(init=False, repr=False)

    def __post_init__(self):
        if len(self.chunks) != len(self.dense_vectors):
            raise ValueError("片段数量与向量数量不一致")
        self._bm25 = BM25([tokenize(chunk_text_for_matching(c)) for c in self.chunks])

    # ---- 单路召回 -------------------------------------------------------
    def dense_ranking(self, query: str) -> tuple[list[int], np.ndarray]:
        scores = self.dense_vectors @ self.encode_query(query)
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order], scores

    def bm25_ranking(self, query: str) -> tuple[list[int], np.ndarray]:
        scores = self._bm25.scores(tokenize(query), self.bm25_max_df_ratio)
        order = np.argsort(-scores, kind="stable")
        # BM25 得分为 0 的文档与问题没有任何共同词项，不算召回。
        return [int(i) for i in order if scores[i] > 0], scores

    # ---- 精排 -----------------------------------------------------------
    def rerank(self, query: str, candidates: Sequence[int]) -> list[tuple[int, float]]:
        if self.reranker is None:
            raise ValueError("服务未加载 reranker，无法使用 *_rerank 方法；请用 RAG_RETRIEVAL_METHOD=hybrid_rerank 启动")
        pairs = [(query, chunk_text_for_matching(self.chunks[i])) for i in candidates]
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        scored = list(zip(candidates, (float(s) for s in scores)))
        return sorted(scored, key=lambda item: (-item[1], item[0]))

    # ---- 对外接口 -------------------------------------------------------
    def search(self, query: str, method: str = "hybrid", top_k: int = 5) -> dict:
        if method not in METHODS:
            raise ValueError(f"不支持的检索方法：{method}")

        timings: dict[str, float] = {}
        started = perf_counter()

        need_dense = method in {"dense", "hybrid", "dense_rerank", "hybrid_rerank"}
        need_bm25 = method in {"bm25", "hybrid", "hybrid_rerank"}

        dense_order = dense_scores = bm25_order = bm25_scores = None
        if need_dense:
            t = perf_counter()
            dense_order, dense_scores = self.dense_ranking(query)
            timings["dense_seconds"] = perf_counter() - t
        if need_bm25:
            t = perf_counter()
            bm25_order, bm25_scores = self.bm25_ranking(query)
            timings["bm25_seconds"] = perf_counter() - t

        if method == "dense":
            ranked = [(i, float(dense_scores[i])) for i in dense_order]
        elif method == "bm25":
            ranked = [(i, float(bm25_scores[i])) for i in bm25_order]
        else:
            if method.startswith("hybrid"):
                depth = self.candidate_depth
                # BM25 没有任何有效词项命中时为空列表，此时等价于纯向量检索。
                ranked = rrf_fuse(
                    [dense_order[:depth], bm25_order[:depth]],
                    k=self.rrf_k,
                    weights=[1.0, self.bm25_weight],
                )
            else:  # dense_rerank
                ranked = [(i, float(dense_scores[i])) for i in dense_order]

            if method.endswith("_rerank"):
                t = perf_counter()
                candidates = [i for i, _ in ranked[: self.candidate_depth]]
                ranked = self.rerank(query, candidates)
                timings["rerank_seconds"] = perf_counter() - t

        timings["total_seconds"] = perf_counter() - started

        dense_rank_of = (
            {idx: r for r, idx in enumerate(dense_order, 1)} if dense_order else {}
        )
        bm25_rank_of = (
            {idx: r for r, idx in enumerate(bm25_order, 1)} if bm25_order else {}
        )

        results = []
        for rank, (index, score) in enumerate(ranked[:top_k], start=1):
            results.append({
                "rank": rank,
                "score": score,
                "signals": {
                    "dense_rank": dense_rank_of.get(index),
                    "dense_score": (
                        float(dense_scores[index]) if dense_scores is not None else None
                    ),
                    "bm25_rank": bm25_rank_of.get(index),
                    "bm25_score": (
                        float(bm25_scores[index]) if bm25_scores is not None else None
                    ),
                },
                **self.chunks[index],
            })

        return {
            "retrieval_method": method,
            "top_k": top_k,
            "params": {
                "candidate_depth": self.candidate_depth,
                "rrf_k": self.rrf_k,
                "bm25_weight": self.bm25_weight,
                "bm25_max_df_ratio": self.bm25_max_df_ratio,
                "bm25_k1": self._bm25.k1,
                "bm25_b": self._bm25.b,
                "reranker": RERANK_MODEL_ID if method.endswith("_rerank") else None,
            },
            "timings": timings,
            "results": results,
        }


def load_reranker(device: str | None = None, max_length: int = 1024):
    """加载 Cross-encoder；首次运行会从 Hugging Face 下载约 2.3GB 权重。"""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL_ID, max_length=max_length, device=device)
