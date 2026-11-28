# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy",
#     "sentence-transformers",
# ]
# ///

import hashlib
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent

# 语料目录由环境变量 RAG_CORPUS 决定，默认 httpx 英文文档（见 corpus_config.py）。
from corpus_config import CORPUS_DIR  # noqa: E402

MODEL_ID = "BAAI/bge-m3"

# 固定模型版本，避免以后模型更新影响实验结果。
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

INDEX_PATH = CORPUS_DIR / "dense_index.npz"


def index_metadata(model, raw_chunks):
    """数据、模型和依赖版本；与缓存不一致时会重建向量。"""
    return {
        "snapshot_id": CORPUS_DIR.name,
        "chunks_sha256": hashlib.sha256(raw_chunks).hexdigest(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "document_input": "section_plus_text_v1",
        "normalize_embeddings": True,
        "max_seq_length": model.max_seq_length,
        "packages": {
            name: version(name)
            for name in (
                "sentence-transformers",
                "transformers",
                "torch",
                "numpy",
            )
        },
    }


def check_lengths(model, texts):
    """检查实际 Token 数，避免编码时悄悄截断文本。"""
    lengths = [
        len(
            model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        )
        for text in texts
    ]

    longest = max(lengths, default=0)

    if longest > model.max_seq_length:
        raise ValueError(
            f"最长输入为 {longest} Token，"
            f"超过模型上限 {model.max_seq_length}，需要进一步切分。"
        )

    return longest


def load_or_build_vectors(model, chunks, metadata):
    """已有匹配的向量缓存就复用，否则重新编码。"""
    if INDEX_PATH.exists():
        with np.load(INDEX_PATH, allow_pickle=False) as saved:
            saved_metadata = json.loads(saved["metadata"].item())

            if saved_metadata == metadata:
                vectors = saved["vectors"]
                expected_shape = (
                    len(chunks),
                    model.get_sentence_embedding_dimension(),
                )

                if vectors.shape == expected_shape:
                    print(f"复用文档向量：{vectors.shape}")
                    return vectors

        print("文档或模型配置已变化，重新建立向量索引。")

    # 标题帮助模型理解上下文；原文仍完整保留在 chunks 中。
    texts = [
        f"{chunk['section']}\n\n{chunk['text']}"
        for chunk in chunks
    ]

    longest = check_lengths(model, texts)
    print(f"最长编码输入：{longest} Token")
    print(f"正在编码 {len(texts)} 个片段……")

    vectors = model.encode(
        texts,
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    # 先写临时文件，再替换，避免中途退出留下半份索引。
    temporary_path = INDEX_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary_path,
        vectors=vectors,
        metadata=json.dumps(metadata, ensure_ascii=False),
    )
    temporary_path.replace(INDEX_PATH)

    print(f"文档向量已保存：{vectors.shape}")
    return vectors


def search(model, vectors, chunks, query, top_k=5):
    """编码问题，并按余弦相似度返回最相关的片段。"""
    check_lengths(model, [query])

    query_vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]

    # 向量已经归一化，因此点积等于余弦相似度。
    scores = vectors @ query_vector
    indices = np.argsort(-scores, kind="stable")[:top_k]

    return [
        {
            "rank": rank,
            "score": float(scores[index]),
            **chunks[int(index)],
        }
        for rank, index in enumerate(indices, start=1)
    ]


def main():
    chunks_path = CORPUS_DIR / "chunks.jsonl"
    raw_chunks = chunks_path.read_bytes()

    chunks = [
        json.loads(line)
        for line in raw_chunks.decode("utf-8").splitlines()
        if line.strip()
    ]

    if not chunks:
        raise ValueError("语料中没有可检索的片段。")

    print(f"已读取 {len(chunks)} 个片段")
    print("正在加载 BGE-M3，首次运行需要下载模型……")

    model = SentenceTransformer(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    print(f"模型运行设备：{model.device}")

    # 同时记录数据、模型和依赖版本，防止混用不匹配的向量。
    metadata = index_metadata(model, raw_chunks)

    vectors = load_or_build_vectors(model, chunks, metadata)
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)

    print("\n检索已就绪，输入问题；输入 q 退出。")

    while True:
        query = input("\n问题：").strip()

        if query.lower() in {"q", "quit", "exit"}:
            break
        if not query:
            continue

        start = perf_counter()
        results = search(model, vectors, chunks, query)
        elapsed = perf_counter() - start

        for item in results:
            print(
                f"\n[{item['rank']}] "
                f"相似度：{item['score']:.4f}"
            )
            print(f"章节：{item['section']}")
            print(f"来源：{item['source_url']}")
            print("原文预览：")
            print(item["text"][:700])

        now = datetime.now().astimezone()
        report = {
            "created_at": now.isoformat(),
            "query": query,
            "retrieval_method": "dense_cosine_exact",
            "elapsed_seconds": round(elapsed, 4),
            "index_metadata": metadata,
            "results": results,
        }

        report_path = reports_dir / (
            f"retrieval-{now.strftime('%Y%m%d-%H%M%S-%f')}.json"
        )
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"\n本次检索耗时：{elapsed:.3f} 秒")
        print(f"完整检索记录：{report_path}")


if __name__ == "__main__":
    main()