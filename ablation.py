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
"""离线检索消融实验：同一评测集、同一语料上对比多种检索方案。

不启动 HTTP 服务、不调用大模型，结果可完全复现：
    uv run ablation.py                      # 全部方案，dev + test
    uv run ablation.py --split test         # 只看 test
    uv run ablation.py --configs dense hybrid_naive hybrid   # 跳过 reranker
"""

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sentence_transformers import SentenceTransformer

from corpus_config import HYBRID_PARAMS, default_dataset, report_prefix
from hybrid_retrieval import HybridRetriever, load_reranker
from retrieval_metrics import auroc, percentile, score_ranking
from semantic_search import (
    CORPUS_DIR,
    MODEL_ID,
    MODEL_REVISION,
    PROJECT_DIR,
    index_metadata,
    load_or_build_vectors,
)

TOP_K = 5

# 调参只在 dev 上做（见 tune_hybrid.py），test 只用于最终报告。
TUNED = HYBRID_PARAMS  # 按语料配置，只在 dev 上调出（corpus_config.PROFILES）

# 名称 → (检索方法, 检索器参数)。hybrid_naive 保留在表里，作为"试过但没用"的对照。
CONFIGS = {
    "dense": ("dense", {}),
    "bm25": ("bm25", TUNED),
    "hybrid_naive": ("hybrid", {"bm25_max_df_ratio": 1.0, "bm25_weight": 1.0}),
    "hybrid": ("hybrid", TUNED),
    "dense_rerank": ("dense_rerank", {}),
    "hybrid_rerank": ("hybrid_rerank", TUNED),
}
METRICS = ("hit_at_1", f"recall_at_{TOP_K}", f"complete_at_{TOP_K}", f"mrr_at_{TOP_K}", f"ndcg_at_{TOP_K}")


def load_dataset(path: Path, raw_chunks: bytes, known_ids: set[str]):
    raw = path.read_bytes()
    dataset = json.loads(raw)
    if dataset["chunks_sha256"] != hashlib.sha256(raw_chunks).hexdigest():
        raise ValueError("评测集与当前语料的哈希不一致")
    seen = set()
    for case in dataset["cases"]:
        if case["case_id"] in seen:
            raise ValueError(f"重复编号：{case['case_id']}")
        seen.add(case["case_id"])
        answerable = case.get("answerable", True)
        if answerable and not case["evidence_groups"]:
            raise ValueError(f"{case['case_id']} 可回答但没有证据组")
        if not answerable and case["evidence_groups"]:
            raise ValueError(f"{case['case_id']} 标为不可回答却有证据组")
        for group in case["evidence_groups"]:
            if not group or not set(group) <= known_ids:
                raise ValueError(f"{case['case_id']} 的证据组为空或引用了不存在的片段")
    return dataset, hashlib.sha256(raw).hexdigest()


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    summary = {
        metric: sum(r["metrics"][metric] for r in answerable) / len(answerable)
        for metric in METRICS
    } if answerable else {}
    latencies = [r["latency_seconds"] for r in rows]
    summary["latency_p50_ms"] = percentile(latencies, 50) * 1000
    summary["latency_p95_ms"] = percentile(latencies, 95) * 1000
    summary["answerable_cases"] = len(answerable)

    pos = [r["top1_score"] for r in rows if r["answerable"]]
    neg = [r["top1_score"] for r in rows if not r["answerable"]]
    summary["abstain_auroc"] = auroc(pos, neg)
    return summary


def fmt(value, pct=True):
    if value is None:
        return "—"
    return f"{value:.1%}" if pct else f"{value:.3f}"


def render_markdown(report):
    lines = [
        f"# 检索消融实验（split={report['split']}，Top-{TOP_K}）",
        "",
        f"- 评测集：`{report['dataset_path']}`（sha256 `{report['dataset_sha256'][:12]}`）",
        f"- 语料：`{report['index_metadata']['snapshot_id']}`，{report['chunk_count']} 个片段",
        f"- 题目：{report['case_count']} 道，其中可回答 {report['answerable_count']} 道"
        f"（检索指标只在可回答题上计算），不可回答 {report['case_count'] - report['answerable_count']} 道",
        f"- 设备：{report['device']}；延迟为单条查询的进程内检索耗时，不含网络与大模型",
        "",
        "## 总体",
        "",
        "| 方案 | Hit@1 | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | P50 延迟 | P95 延迟 | 拒答 AUROC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for method, s in report["summary"].items():
        lines.append(
            f"| {method} | {fmt(s['hit_at_1'])} | {fmt(s['recall_at_5'])} | "
            f"{fmt(s['complete_at_5'])} | {fmt(s['mrr_at_5'], False)} | "
            f"{fmt(s['ndcg_at_5'], False)} | {s['latency_p50_ms']:.0f} ms | "
            f"{s['latency_p95_ms']:.0f} ms | {fmt(s['abstain_auroc'], False)} |"
        )

    lines += [
        "",
        "拒答 AUROC：用 Top-1 得分区分可回答题与不可回答题的能力，0.5 等于随机。"
        "hybrid 的 Top-1 得分是 RRF 名次分，本身不适合做拒答阈值。",
        "",
        f"调好的混合检索参数（只在 dev 上选）：{json.dumps(TUNED)}；"
        f"RRF k={report['params'].get('hybrid', {}).get('rrf_k', '—')}，"
        f"候选深度 {report['params'].get('hybrid', {}).get('candidate_depth', '—')}。",
        "",
        "## 分题型 Recall@5",
        "",
    ]
    categories = sorted(report["by_category"][next(iter(report["by_category"]))])
    lines.append("| 方案 | " + " | ".join(categories) + " |")
    lines.append("|---" * (len(categories) + 1) + "|")
    for method, per_cat in report["by_category"].items():
        lines.append(
            f"| {method} | "
            + " | ".join(
                f"{per_cat[c]['recall_at_5']:.1%} (n={per_cat[c]['n']})" for c in categories
            )
            + " |"
        )

    lines += ["", "## 未找全证据的题目", ""]
    for method, misses in report["misses"].items():
        lines.append(f"- **{method}**（{len(misses)} 道）：" + ("、".join(misses) or "无"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=default_dataset())
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--candidate-depth", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    raw_chunks = (CORPUS_DIR / "chunks.jsonl").read_bytes()
    chunks = [json.loads(line) for line in raw_chunks.decode("utf-8").splitlines() if line.strip()]
    known_ids = {c["chunk_id"] for c in chunks}
    dataset, dataset_hash = load_dataset(args.dataset, raw_chunks, known_ids)
    cases = [c for c in dataset["cases"] if args.split == "all" or c["split"] == args.split]

    print("加载 BGE-M3……")
    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION)
    metadata = index_metadata(model, raw_chunks)
    vectors = load_or_build_vectors(model, chunks, metadata)

    def encode_query(q):
        return model.encode([q], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]

    reranker = None
    if any(CONFIGS[name][0].endswith("_rerank") for name in args.configs):
        print("加载 reranker（首次运行需下载）……")
        reranker = load_reranker()

    retriever = HybridRetriever(
        chunks=chunks,
        dense_vectors=vectors,
        encode_query=encode_query,
        reranker=reranker,
        candidate_depth=args.candidate_depth,
        rrf_k=args.rrf_k,
    )

    per_method = {}
    params_used = {}
    for name in args.configs:
        method, overrides = CONFIGS[name]
        retriever.bm25_max_df_ratio = overrides.get("bm25_max_df_ratio", 1.0)
        retriever.bm25_weight = overrides.get("bm25_weight", 1.0)
        warm = retriever.search(cases[0]["question"], method=method, top_k=TOP_K)  # 预热，不计时
        params_used[name] = {"method": method, **warm["params"]}
        rows = []
        for case in cases:
            result = retriever.search(case["question"], method=method, top_k=TOP_K)
            ids = [r["chunk_id"] for r in result["results"]]
            answerable = case.get("answerable", True)
            rows.append({
                "case_id": case["case_id"],
                "category": case.get("category", "uncategorized"),
                "answerable": answerable,
                "retrieved_ids": ids,
                "top1_score": result["results"][0]["score"] if result["results"] else float("-inf"),
                "latency_seconds": result["timings"]["total_seconds"],
                "metrics": score_ranking(ids, case["evidence_groups"], TOP_K) if answerable else None,
            })
        per_method[name] = rows
        s = summarize(rows)
        print(
            f"{name:>14} | Recall@5 {s['recall_at_5']:.1%} | Complete@5 {s['complete_at_5']:.1%}"
            f" | MRR {s['mrr_at_5']:.3f} | P95 {s['latency_p95_ms']:.0f}ms"
        )

    by_category = {}
    for method, rows in per_method.items():
        groups = defaultdict(list)
        for r in rows:
            if r["answerable"]:
                groups[r["category"]].append(r["metrics"]["recall_at_5"])
        by_category[method] = {
            cat: {"recall_at_5": sum(v) / len(v), "n": len(v)} for cat, v in groups.items()
        }

    now = datetime.now().astimezone()
    report = {
        "created_at": now.isoformat(),
        "split": args.split,
        "top_k": TOP_K,
        "dataset_path": args.dataset.name,
        "dataset_sha256": dataset_hash,
        "index_metadata": metadata,
        "chunk_count": len(chunks),
        "case_count": len(cases),
        "answerable_count": sum(c.get("answerable", True) for c in cases),
        "device": str(model.device),
        "params": params_used,
        "summary": {m: summarize(rows) for m, rows in per_method.items()},
        "by_category": by_category,
        "misses": {
            m: [r["case_id"] for r in rows if r["answerable"] and not r["metrics"]["complete_at_5"]]
            for m, rows in per_method.items()
        },
        "rows": per_method,
    }

    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    stem = f"{report_prefix()}ablation-{args.split}-{now.strftime('%Y%m%d-%H%M%S')}"
    (reports_dir / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = render_markdown(report)
    (reports_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"报告：reports/{stem}.md")


if __name__ == "__main__":
    main()
