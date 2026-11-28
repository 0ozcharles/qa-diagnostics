import numpy as np
import pytest

from hybrid_retrieval import BM25, HybridRetriever, rrf_fuse, tokenize


def test_tokenize_keeps_identifier_and_subwords():
    tokens = tokenize("设置 max_keepalive_connections 和 trust_env")
    assert "max_keepalive_connections" in tokens
    assert {"keepalive", "connections", "trust", "env"} <= set(tokens)


def test_tokenize_drops_english_stopwords():
    assert "the" not in tokenize("the Client")
    assert "client" in tokenize("the Client")


def test_tokenize_chinese_produces_terms():
    assert tokenize("连接池超时")  # jieba 或二元组退化方案都应产出词项


def test_bm25_prefers_document_with_rare_term():
    docs = [["proxy", "client"], ["timeout", "client"], ["client"]]
    scores = BM25(docs).scores(["proxy"])
    assert scores.argmax() == 0
    assert scores[1] == scores[2] == 0


def test_bm25_df_filter_ignores_common_terms():
    docs = [["httpx", "proxy"], ["httpx", "timeout"], ["httpx"]]
    bm25 = BM25(docs)
    assert bm25.informative_terms(["httpx", "proxy"], max_df_ratio=0.5) == ["proxy"]
    assert not bm25.scores(["httpx"], max_df_ratio=0.5).any()


def test_rrf_formula_and_tie_break():
    fused = dict(rrf_fuse([[1, 2], [2, 3]], k=60))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] == pytest.approx(1 / 61)
    assert [i for i, _ in rrf_fuse([[5], [4]], k=60)] == [4, 5]  # 同分按下标


def test_rrf_weights():
    fused = dict(rrf_fuse([[1], [2]], k=0, weights=[1.0, 0.5]))
    assert fused == {1: 1.0, 2: 0.5}
    with pytest.raises(ValueError):
        rrf_fuse([[1]], weights=[1.0, 2.0])


def _retriever(**kwargs):
    chunks = [
        {"chunk_id": f"c{i}", "section": s, "text": t}
        for i, (s, t) in enumerate([
            ("Proxies", "Use the proxy parameter. NO_PROXY disables proxies."),
            ("Timeouts", "PoolTimeout is raised when the pool is exhausted."),
            ("Clients", "A Client reuses connections."),
        ])
    ]
    vectors = np.eye(3, dtype=np.float32)
    # 假的向量模型：问题永远最像第 3 个片段，便于观察 BM25 的作用。
    return HybridRetriever(chunks, vectors, lambda q: np.array([0.1, 0.2, 0.9]), **kwargs)


def test_dense_and_bm25_rankings_differ():
    r = _retriever()
    assert r.search("PoolTimeout 是什么", "dense", 1)["results"][0]["chunk_id"] == "c2"
    assert r.search("PoolTimeout 是什么", "bm25", 1)["results"][0]["chunk_id"] == "c1"


def test_hybrid_falls_back_to_dense_when_bm25_has_no_terms():
    r = _retriever()
    dense = [x["chunk_id"] for x in r.search("完全不相关", "dense", 3)["results"]]
    hybrid = [x["chunk_id"] for x in r.search("完全不相关", "hybrid", 3)["results"]]
    assert hybrid == dense


def test_hybrid_reports_signals_and_params():
    out = _retriever(bm25_weight=0.3).search("NO_PROXY", "hybrid", 2)
    top = out["results"][0]
    assert set(top["signals"]) == {"dense_rank", "dense_score", "bm25_rank", "bm25_score"}
    assert out["params"]["bm25_weight"] == 0.3
    assert "total_seconds" in out["timings"]


def test_rerank_without_model_is_clear_error():
    with pytest.raises(ValueError, match="reranker"):
        _retriever().search("x", "hybrid_rerank", 1)


def test_rerank_reorders_candidates():
    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            return [10.0 if "PoolTimeout" in text else 0.0 for _, text in pairs]

    out = _retriever(reranker=FakeReranker()).search("pool", "dense_rerank", 1)
    assert out["results"][0]["chunk_id"] == "c1"
