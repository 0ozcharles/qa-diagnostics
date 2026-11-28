# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==2.5.4",
#     "sentence-transformers==6.2.0",
#     "transformers==5.20.2",
#     "torch==2.14.1",
#     "jieba==0.42.1",
# ]
# ///
"""只在 dev 上网格搜索混合检索参数，避免在 test 上调参。结果同时写入 reports/。

    uv run tune_hybrid.py
    RAG_CORPUS=cnlaw uv run tune_hybrid.py
"""

import hashlib
import json
from datetime import datetime
from itertools import product

from sentence_transformers import SentenceTransformer

from corpus_config import default_dataset, report_prefix
from hybrid_retrieval import HybridRetriever
from retrieval_metrics import score_ranking
from semantic_search import (
    CORPUS_DIR,
    MODEL_ID,
    MODEL_REVISION,
    PROJECT_DIR,
    index_metadata,
    load_or_build_vectors,
)

MAX_DF_RATIOS = (1.0, 0.5, 0.3, 0.2, 0.1)
BM25_WEIGHTS = (1.0, 0.5, 0.3)


def main():
    raw = (CORPUS_DIR / "chunks.jsonl").read_bytes()
    chunks = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION)
    vectors = load_or_build_vectors(model, chunks, index_metadata(model, raw))

    cache = {}

    def encode(query):
        if query not in cache:
            cache[query] = model.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )[0]
        return cache[query]

    dataset_path = default_dataset()
    dataset_raw = dataset_path.read_bytes()
    dataset = json.loads(dataset_raw)
    dev = [c for c in dataset["cases"] if c["split"] == "dev" and c.get("answerable", True)]
    retriever = HybridRetriever(chunks, vectors, encode)

    def evaluate(method):
        rows = [
            score_ranking(
                [r["chunk_id"] for r in retriever.search(c["question"], method, 5)["results"]],
                c["evidence_groups"],
            )
            for c in dev
        ]
        n = len(rows)
        return {
            "recall_at_5": sum(r["recall_at_5"] for r in rows) / n,
            "complete_at_5": sum(r["complete_at_5"] for r in rows) / n,
            "mrr_at_5": sum(r["mrr_at_5"] for r in rows) / n,
        }

    lines = []

    def out(line=""):
        print(line)
        lines.append(line)

    out("# 混合检索调参（dev，Top-5）")
    out()
    out(f"- 语料：`{CORPUS_DIR.name}`，{len(chunks)} 个片段")
    out(f"- 评测集：`{dataset_path.name}`（sha256 `{hashlib.sha256(dataset_raw).hexdigest()[:12]}`），"
        f"dev 可回答题 {len(dev)} 道；test 不参与")
    out()
    out("| 配置 | Recall@5 | Complete@5 | MRR@5 |")
    out("|---|---|---|---|")
    base = evaluate("dense")
    out(f"| dense | {base['recall_at_5']:.1%} | {base['complete_at_5']:.1%} | {base['mrr_at_5']:.3f} |")

    best = None
    for ratio, weight in product(MAX_DF_RATIOS, BM25_WEIGHTS):
        retriever.bm25_max_df_ratio = ratio
        retriever.bm25_weight = weight
        m = evaluate("hybrid")
        out(
            f"| hybrid max_df={ratio} w={weight} | {m['recall_at_5']:.1%} | "
            f"{m['complete_at_5']:.1%} | {m['mrr_at_5']:.3f} |"
        )
        key = (m["recall_at_5"], m["mrr_at_5"])
        if best is None or key > best[0]:
            best = (key, ratio, weight)

    out()
    out(f"hybrid 在 dev 上的最优组合：bm25_max_df_ratio={best[1]}, bm25_weight={best[2]}"
        f"（Recall@5 {best[0][0]:.1%}；纯向量 {base['recall_at_5']:.1%}）")

    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    path = reports_dir / f"{report_prefix()}tune-dev-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告：reports/{path.name}")


if __name__ == "__main__":
    main()
