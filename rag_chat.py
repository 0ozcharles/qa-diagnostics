# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy",
#     "sentence-transformers",
#     "httpx>=0.28,<1",
#     "jieba==0.42.1",
# ]
# ///

import json
import os
from datetime import datetime
from getpass import getpass
from time import perf_counter
from uuid import uuid4
from retrieval_modes import retrieve_with_trace, summarize_usage

import httpx
from sentence_transformers import SentenceTransformer

from hybrid_retrieval import METHODS, HybridRetriever, load_reranker
from llm_http import post_json
from semantic_search import (
    CORPUS_DIR,
    MODEL_ID,
    MODEL_REVISION,
    PROJECT_DIR,
    index_metadata,
    load_or_build_vectors,
)

# 按语料配置（只在 dev 上选出），见 corpus_config.PROFILES：
# 默认检索方法（httpx 为 hybrid，法规为 dense，可用环境变量 RAG_RETRIEVAL_METHOD 覆盖）与混合检索参数。
from corpus_config import DEFAULT_RETRIEVAL_METHOD, HYBRID_PARAMS, apply_domain  # noqa: E402
from rag_answer import (
    MODEL as CHAT_MODEL,
    SYSTEM_PROMPT,
    check_citations,
)

REPAIR_PROMPT = (
    "你上一次的输出没有通过引用校验：{error}\n"
    "请修正后重新输出完整的 JSON 对象（包含 status、answer、citations）。"
    "quote 必须从对应片段 text 中逐字复制；answer 中的 [Sx] 标记必须与 citations 一一对应。"
)


class RAGApp:
    def __init__(self, api_key, retrieval_method=None, repair_on_check_failure=True):
        """启动时加载一次模型、文档和向量。

        repair_on_check_failure：引用校验失败时，把错误交还模型重试一次。
        """
        self.repair_on_check_failure = repair_on_check_failure
        raw_chunks = (CORPUS_DIR / "chunks.jsonl").read_bytes()
        self.chunks = [
            json.loads(line)
            for line in raw_chunks.decode("utf-8").splitlines()
            if line.strip()
        ]

        if not self.chunks:
            raise ValueError("知识库没有可检索的片段。")

        print("正在加载检索模型……")
        self.model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
        )

        # 与原检索脚本使用相同的元数据，便于复用向量缓存。
        self.metadata = index_metadata(self.model, raw_chunks)

        self.vectors = load_or_build_vectors(
            self.model,
            self.chunks,
            self.metadata,
        )

        self.retrieval_method = (
            retrieval_method
            or os.environ.get("RAG_RETRIEVAL_METHOD", "").strip()
            or DEFAULT_RETRIEVAL_METHOD
        )
        if self.retrieval_method not in METHODS:
            raise ValueError(f"不支持的检索方法：{self.retrieval_method}")

        # Cross-encoder 较大，只有选择 *_rerank 时才加载。
        reranker = None
        if self.retrieval_method.endswith("_rerank"):
            print("正在加载 reranker……")
            reranker = load_reranker()

        self.retriever = HybridRetriever(
            chunks=self.chunks,
            dense_vectors=self.vectors,
            encode_query=self.encode_query,
            reranker=reranker,
            **HYBRID_PARAMS,
        )

        self.reports_dir = PROJECT_DIR / "reports"
        self.reports_dir.mkdir(exist_ok=True)

        self.client = httpx.Client(
            base_url="https://api.deepseek.com",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(120.0, connect=15.0),
        )
    def encode_query(self, query):
        return self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

    def search(self, question, top_k=5, method=None):
        """返回完整检索结果，包括方法、参数和分阶段耗时。"""
        return self.retriever.search(
            question,
            method=method or self.retrieval_method,
            top_k=top_k,
        )

    def retrieve(self, question, top_k=5):
        """执行检索，便于实验时替换这一环节。"""
        return self.search(question, top_k=top_k)["results"]
    def select_prompt_sources(self, results):
        """决定哪些检索结果进入模型输入。默认全部进入；故障注入实验会覆盖它。"""
        return results

    def _generate(self, request_body, trace):
        """调用一次回答模型，返回 (解析后的 JSON, 原始响应)。trace 记录 HTTP 状态和异常原文。"""
        response = post_json(self.client, "/chat/completions", request_body)
        trace["http_status"] = response.status_code

        try:
            data = response.json()
        except ValueError:
            trace["response_text"] = response.text[:2000]
            response.raise_for_status()
            raise ValueError("回答接口返回的内容不是 JSON")

        trace["api_response"] = data
        response.raise_for_status()

        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(f"生成未正常结束：{choice['finish_reason']}")

        content = choice["message"]["content"]
        if not content:
            raise ValueError("模型返回了空回答")

        return json.loads(content), data

    def ask(self, question, top_k=5, retrieval_mode="fast"):
        """完成一次问答，支持普通和增强检索，并保存完整记录。"""
        question = question.strip()

        if not question:
            raise ValueError("问题不能为空")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k 必须是 1～10 的整数")
        if retrieval_mode not in {"fast", "enhanced"}:
            raise ValueError("不支持的 retrieval_mode")

        now = datetime.now().astimezone()
        run_id = uuid4().hex
        report_path = self.reports_dir / (
            f"chat-{now.strftime('%Y%m%d-%H%M%S')}-{run_id[:8]}.json"
        )

        report = {
            "run_id": run_id,
            "created_at": now.isoformat(),
            "query": question,
            "retrieval_mode": retrieval_mode,
            "status": "running",
            "citation_check": "not_run",
            "generation_call_attempted": False,
            "report_path": str(report_path),
            "retrieval": {},
        }

        total_start = perf_counter()
        stage = "retrieval"

        try:
            retrieve_with_trace(
                app=self,
                question=question,
                top_k=top_k,
                mode=retrieval_mode,
                trace=report["retrieval"],
            )

            results = report["retrieval"]["results"]
            sources = {
                f"S{i}": item
                for i, item in enumerate(self.select_prompt_sources(results), start=1)
            }
            report["sources"] = sources

            stage = "prompt"
            user_input = {
                "question": question,
                "sources": [
                    {
                        "source_id": source_id,
                        "source_version": item["source_version"],
                        "section": item["section"],
                        "text": item["text"],
                    }
                    for source_id, item in sources.items()
                ],
            }

            # 两种模式继续使用相同的回答提示词和生成参数。
            request_body = {
                "model": CHAT_MODEL,
                "messages": [
                    {"role": "system", "content": apply_domain(SYSTEM_PROMPT)},
                    {
                        "role": "user",
                        "content": json.dumps(
                            user_input,
                            ensure_ascii=False,
                        ),
                    },
                ],
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "temperature": 0,
                "max_tokens": 2000,
                "stream": False,
            }
            report["request"] = request_body

            stage = "generation"
            generation_start = perf_counter()
            report["generation_call_attempted"] = True

            try:
                answer, data = self._generate(request_body, report)
                report["api_response"] = data
                report["answer"] = answer
            finally:
                report["generation_elapsed_seconds"] = round(
                    perf_counter() - generation_start, 4
                )

            stage = "citation_check"
            try:
                check_citations(answer, sources)
                report["first_attempt_check"] = "passed"
            except ValueError as first_error:
                report["first_attempt_check"] = f"failed: {first_error}"
                if not self.repair_on_check_failure:
                    raise

                # 自我修正：把校验错误和上一次输出交还模型，只重试一次。
                stage = "repair"
                repair_body = dict(request_body)
                repair_body["messages"] = request_body["messages"] + [
                    {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
                    {"role": "user", "content": REPAIR_PROMPT.format(error=first_error)},
                ]
                repair = {"trigger_error": str(first_error), "first_answer": answer}
                report["repair"] = repair
                repair_start = perf_counter()
                try:
                    answer, data = self._generate(repair_body, repair)
                    repair["api_response"] = data
                    report["answer"] = answer
                finally:
                    repair["elapsed_seconds"] = round(perf_counter() - repair_start, 4)

                stage = "citation_check"
                check_citations(answer, sources)

            report["citation_check"] = "passed"
            report["status"] = "ok"

        except KeyboardInterrupt:
            report["status"] = "interrupted"
            report["failed_stage"] = stage
            report["error"] = "运行被中断"
            raise

        except Exception as exc:
            if stage == "retrieval":
                stage = report["retrieval"].get(
                    "failed_step", "retrieval"
                )

            report["status"] = "error"
            report["failed_stage"] = stage
            report["error"] = f"{type(exc).__name__}: {exc}"

            if stage == "citation_check":
                report["citation_check"] = "failed"

        finally:
            report["usage"] = summarize_usage(report)
            report["total_elapsed_seconds"] = round(
                perf_counter() - total_start, 4
            )

            # 完整写入临时文件后再替换，避免读到半份报告。
            temporary_path = report_path.with_suffix(".tmp")
            temporary_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(report_path)

        return report

    def close(self):
        self.client.close()


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        api_key = getpass("DeepSeek API Key（输入不显示）：").strip()
    if not api_key:
        raise ValueError("没有输入 API Key。")

    app = RAGApp(api_key)

    try:
        print("\nRAG 问答已就绪。输入问题；输入 q 退出。")

        while True:
            try:
                question = input("\n问题：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n退出问答。")
                break

            if question.lower() in {"q", "quit", "exit"}:
                break
            if not question:
                continue

            print("正在检索并生成回答……")
            report = app.ask(question)

            if report["status"] == "ok":
                answer = report["answer"]
                print(f"\n回答状态：{answer['status']}")
                print("\n" + answer["answer"])

                print("\n引用依据：")
                for citation in answer["citations"]:
                    source_id = citation["source_id"]
                    source = report["sources"][source_id]
                    print(f"\n[{source_id}] {source['section']}")
                    print(citation["quote"])
                    print(source["source_url"])

                usage = report["api_response"].get("usage") or {}
                print(
                    "\nToken 用量："
                    f"输入 {usage.get('prompt_tokens', '未知')}，"
                    f"输出 {usage.get('completion_tokens', '未知')}"
                )
            else:
                print(f"\n失败阶段：{report['failed_stage']}")
                print(report["error"])

            print(
                f"\n本次处理耗时："
                f"{report['total_elapsed_seconds']:.3f} 秒"
            )
            print(f"完整记录：{report['report_path']}")

    finally:
        app.close()


if __name__ == "__main__":
    main()