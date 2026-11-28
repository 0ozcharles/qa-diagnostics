# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==2.5.4",
#     "sentence-transformers==6.2.0",
#     "transformers==5.20.2",
#     "torch==2.14.1",
#     "httpx>=0.28,<1",
#     "jieba==0.42.1",
# ]
# ///

import json
import os
from datetime import datetime
from getpass import getpass
from pathlib import Path
from uuid import uuid4

from rag_chat import RAGApp


PROJECT_DIR = Path(__file__).resolve().parent

QUESTION = (
    "我不想让 HTTPX 使用系统环境变量中配置的代理。"
    "请给出 HTTPX 的配置参数，以及客户端和单次请求的写法。"
)

TOP_K = 5

# 这两段都包含 trust_env 的直接依据。
TARGET_CHUNK_IDS = frozenset({
    "httpx:0.28.1:docs/environment_variables.md:d0cdf4d740dc:L1-L10",
    "httpx:0.28.1:docs/environment_variables.md:d0cdf4d740dc:L20-L36",
})

PRIMARY_CHUNK_ID = (
    "httpx:0.28.1:docs/environment_variables.md:d0cdf4d740dc:L1-L10"
)


class ExperimentRAG(RAGApp):
    """复用正常问答流程，只允许实验改变检索候选。"""

    excluded_chunk_ids = frozenset()

    def retrieve(self, question, top_k=5):
        if not self.excluded_chunk_ids:
            return super().retrieve(question, top_k=top_k)

        # 只在本次检索结果中剔除目标片段，与具体检索方法无关。
        # self.chunks、原始向量和磁盘文件均保留。
        widened = super().retrieve(
            question,
            top_k=min(top_k + len(self.excluded_chunk_ids), len(self.chunks)),
        )
        kept = [
            item for item in widened
            if item["chunk_id"] not in self.excluded_chunk_ids
        ][:top_k]

        if len(kept) < top_k:
            raise ValueError("剩余检索候选不足，无法执行本次实验。")

        return [
            {**item, "rank": rank}
            for rank, item in enumerate(kept, start=1)
        ]


def save_manifest(path, manifest):
    """先写临时文件，再替换，避免留下半份实验清单。"""
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def run_experiment(app):
    # 在付费调用之前，确认实验依赖的片段仍在知识库中。
    known_ids = {
        chunk["chunk_id"]
        for chunk in app.chunks
    }

    if not TARGET_CHUNK_IDS.issubset(known_ids):
        raise RuntimeError("目标片段不存在，请先检查语料版本。")

    # 本地检索预检查，不调用 DeepSeek。
    preview = app.retrieve(QUESTION, top_k=TOP_K)
    preview_ids = {
        item["chunk_id"]
        for item in preview
    }

    if PRIMARY_CHUNK_ID not in preview_ids:
        raise RuntimeError(
            "正常检索没有找到核心片段，暂不能作为本实验的对照。"
        )

    experiment_id = uuid4().hex
    experiment_dir = PROJECT_DIR / "experiments" / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = experiment_dir / "manifest.json"

    # 实验设置单独保存，不通过 get_run_trace 返回给诊断 Agent。
    manifest = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "record_origin": "controlled_experiment",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "running",
        "question": QUESTION,
        "top_k": TOP_K,
        "index_metadata": app.metadata,
        "ground_truth": {
            "injected_fault": "retrieval_miss",
            "mechanism": "exclude_chunks_from_retrieval_candidates",
            "excluded_chunk_ids": sorted(TARGET_CHUNK_IDS),
        },
        "runs": [],
    }

    save_manifest(manifest_path, manifest)

    conditions = (
        ("control", frozenset()),
        ("injected", TARGET_CHUNK_IDS),
    )

    try:
        for condition, excluded_ids in conditions:
            app.excluded_chunk_ids = excluded_ids
            print(f"\n正在运行：{condition}")

            # 这里执行真实检索与真实模型调用。
            report = app.ask(QUESTION, top_k=TOP_K)

            retrieved_ids = {
                item["chunk_id"]
                for item in report.get("retrieval", {}).get("results", [])
            }

            target_hits = sorted(
                retrieved_ids & TARGET_CHUNK_IDS
            )

            manifest["runs"].append({
                "condition": condition,
                "run_id": report["run_id"],
                "report_path": report["report_path"],
                "run_status": report["status"],
                "answer_status": report.get("answer", {}).get("status"),
                "retrieved_target_chunk_ids": target_hits,
            })

            save_manifest(manifest_path, manifest)

            print(f"run_id：{report['run_id']}")
            print(f"关键片段命中数：{len(target_hits)}")
            print(f"问答报告：{report['report_path']}")

            if report["status"] != "ok":
                raise RuntimeError(
                    f"{condition} 运行失败："
                    f"{report.get('error', '请检查问答报告')}"
                )

            if condition == "control":
                if PRIMARY_CHUNK_ID not in retrieved_ids:
                    raise RuntimeError("对照运行缺少核心证据。")
            elif target_hits:
                raise RuntimeError(
                    "故障注入没有生效。"
                    "请确认 RAGApp.ask() 已改为调用 self.retrieve()。"
                )

            answer = report["answer"]
            print(f"回答状态：{answer['status']}")
            print(f"回答：{answer['answer']}")

        manifest["status"] = "completed"

    except (Exception, KeyboardInterrupt) as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise

    finally:
        app.excluded_chunk_ids = frozenset()
        save_manifest(manifest_path, manifest)
        print(f"\n实验清单：{manifest_path}")


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()

    if not api_key:
        api_key = getpass(
            "DeepSeek API Key（输入不显示）："
        ).strip()

    if not api_key:
        raise ValueError("没有输入 API Key。")

    app = ExperimentRAG(api_key)

    try:
        run_experiment(app)
    finally:
        app.close()


if __name__ == "__main__":
    main()