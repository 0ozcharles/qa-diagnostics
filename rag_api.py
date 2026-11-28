# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==2.5.4",
#     "sentence-transformers==6.2.0",
#     "transformers==5.20.2",
#     "torch==2.14.1",
#     "httpx>=0.28,<1",
#     "fastapi",
#     "uvicorn",
#     "pydantic>=2,<3",
#     "jieba==0.42.1",
# ]
# ///
import json
from time import perf_counter
from uuid import UUID

import logging
import os
import sys
from contextlib import asynccontextmanager
from getpass import getpass
from threading import Lock
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from rag_chat import RAGApp
from trace_view import compact_trace


logger = logging.getLogger("uvicorn.error")


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)
    # 默认保持纯向量检索，旧评测脚本据此核对基线。
    method: Literal[
        "dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank"
    ] = "dense"


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)
    retrieval_mode: Literal["fast", "enhanced"] = "fast"


class Citation(BaseModel):
    source_id: str
    chunk_id: str
    section: str
    quote: str
    source_url: str


class AskResponse(BaseModel):
    run_id: str
    retrieval_mode: Literal["fast", "enhanced"]
    subqueries: list[str]
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Citation]
    timings: dict[str, float]
    usage: dict

@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时初始化，关闭时释放连接。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("没有提供 DEEPSEEK_API_KEY。")

    # 模型和文档向量在当前服务进程中只加载一次。
    rag = await run_in_threadpool(RAGApp, api_key)
    app.state.rag = rag
    app.state.ask_lock = Lock()

    logger.info("RAG 初始化完成，共 %s 个片段。", len(rag.chunks))

    try:
        yield
    finally:
        await run_in_threadpool(rag.close)


app = FastAPI(
    title="知识库问答服务",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health(request: Request):
    """检查本地服务是否就绪，不调用 DeepSeek。"""
    rag = request.app.state.rag

    return {
        "status": "ready",
        "retrieval_method": rag.retrieval_method,
        "chunk_count": len(rag.chunks),
        "snapshot_id": rag.metadata["snapshot_id"],
        "busy": request.app.state.ask_lock.locked(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request):
    """接收问题，调用已有的 RAG 问答流程。"""
    lock = request.app.state.ask_lock

    # 第一版同时处理一个问答，避免多个请求同时运行本地模型。
    if not lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="当前正在处理另一个问题，请稍后重试。",
            headers={"Retry-After": "2"},
        )

    try:
        report = request.app.state.rag.ask(
            body.question,
            top_k=body.top_k,
            retrieval_mode=body.retrieval_mode,
        )
    except Exception:
        logger.exception("问答执行或报告保存发生异常。")
        raise HTTPException(
            status_code=500,
            detail="服务内部错误，请查看服务终端日志。",
        ) from None
    finally:
        lock.release()

    logger.info(
        "问答状态：%s；完整记录：%s",
        report["status"],
        report["report_path"],
    )

    # 模型调用或引用检查失败时，返回错误状态。
    if report["status"] != "ok":
        stage = report.get("failed_stage", "unknown")
        status_code = (
            502 if stage in {"planning", "generation", "citation_check"} else 500
        )

        logger.error(
            "run_id=%s，失败阶段=%s，原因=%s",
            report["run_id"],
            stage,
            report.get("error"),
        )

        raise HTTPException(
            status_code=status_code,
            detail={
                "run_id": report["run_id"],
                "failed_stage": stage,
                "message": "问答处理失败，详细原因已保存到运行报告。",
            },
        )

    answer = report["answer"]
    sources = report["sources"]

    # 来源地址和片段编号从本地记录取出，保证与引用对应。
    citations = [
        {
            "source_id": item["source_id"],
            "chunk_id": sources[item["source_id"]]["chunk_id"],
            "section": sources[item["source_id"]]["section"],
            "quote": item["quote"],
            "source_url": sources[item["source_id"]]["source_url"],
        }
        for item in answer["citations"]
    ]

    return {
        "run_id": report["run_id"],
        "retrieval_mode": report["retrieval_mode"],
        "subqueries": (
            report["retrieval"]
            .get("planner", {})
            .get("plan", {})
            .get("queries", [])
        ),
        "status": answer["status"],
        "answer": answer["answer"],
        "citations": citations,
        "timings": {
            "retrieval_seconds": report["retrieval"]["elapsed_seconds"],
            "generation_seconds": report["generation_elapsed_seconds"],
            "total_seconds": report["total_elapsed_seconds"],
        },
        "usage": report["usage"],
    }
@app.post("/search")
def search_knowledge(body: SearchRequest, request: Request):
    """只检索知识库，返回原始片段，不调用生成模型。"""
    rag = request.app.state.rag
    lock = request.app.state.ask_lock

    # 与 /ask 共用锁，避免同时操作本地检索模型。
    if not lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="检索模型正在使用中，请稍后重试。",
            headers={"Retry-After": "2"},
        )

    try:
        start = perf_counter()

        result = rag.search(
            body.question,
            top_k=body.top_k,
            method=body.method,
        )

        return {
            "status": "ok",
            "query": body.question,
            # 旧脚本以 dense_cosine_exact 识别纯向量基线。
            "retrieval_method": (
                "dense_cosine_exact"
                if body.method == "dense"
                else body.method
            ),
            "retrieval_params": result["params"],
            "timings": result["timings"],
            "top_k": body.top_k,
            "elapsed_seconds": round(perf_counter() - start, 4),
            "index_metadata": rag.metadata,
            "results": result["results"],
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from None

    except Exception:
        logger.exception("知识库检索失败。")
        raise HTTPException(
            status_code=500,
            detail="检索失败，请查看服务终端日志。",
        ) from None

    finally:
        lock.release()


@app.get("/runs/{run_id}")
def get_run_trace(run_id: UUID, request: Request, view: Literal["compact", "full"] = "compact"):
    """按完整 run_id 读取已经保存的真实问答记录。

    默认返回精简视图（每段原文只出现一次，见 trace_view.py）；view=full 返回原先的完整字段。
    """
    reports_dir = request.app.state.rag.reports_dir
    target_id = run_id.hex
    matched_reports = []

    # 文件名只有 run_id 的前 8 位，所以读取后还要核对完整编号。
    for path in reports_dir.glob(f"chat-*-{target_id[:8]}.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            logger.exception("问答记录读取失败：%s", path.name)
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "report_read_error",
                    "message": "记录暂时无法读取，请稍后重试或检查报告文件。",
                },
            ) from None

        if not isinstance(report, dict):
            raise HTTPException(
                status_code=500,
                detail={
                    "code": "invalid_report",
                    "message": "报告格式错误，应为 JSON 对象。",
                },
            )

        if report.get("run_id") == target_id:
            matched_reports.append(report)

    if not matched_reports:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "run_not_found",
                "run_id": target_id,
                "message": "没有找到这次问答的记录。",
            },
        )

    if len(matched_reports) > 1:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "duplicate_run_id",
                "message": "发现多份相同 run_id 的记录，请检查报告目录。",
            },
        )

    report = matched_reports[0]

    if view == "compact":
        return {"status": "ok", "run": compact_trace(report)}

    # 保留诊断需要的原始信息，包括失败记录。
    fields = (
        "run_id",
        "created_at",
        "query",
        "status",
        "retrieval",
        "request",
        "api_response",
        "answer",
        "citation_check",
        "failed_stage",
        "error",
        "http_status",
        "generation_elapsed_seconds",
        "total_elapsed_seconds",
        "retrieval_mode",
        "usage",
    )

    trace = {
        field: report.get(field)
        for field in fields
    }

    # 把回答中的 S1、S2 等编号映射回具体文档片段。
    # 原文已包含在 retrieval 和 request 中，此处不再复制。
    trace["source_map"] = {
        source_id: {
            "chunk_id": source["chunk_id"],
            "source_url": source["source_url"],
        }
        for source_id, source in report.get("sources", {}).items()
    }

    return {
        "status": "ok",
        "run": trace,
    }
if __name__ == "__main__":
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        # 容器或后台进程里没有终端，无法交互输入，直接给出提示。
        if not sys.stdin.isatty():
            raise SystemExit("没有提供 DEEPSEEK_API_KEY：请先在终端里 export DEEPSEEK_API_KEY（用 Docker 时由宿主机环境传入）。")
        os.environ["DEEPSEEK_API_KEY"] = getpass(
            "DeepSeek API Key（输入不显示）："
        ).strip()

    uvicorn.run(
        app,
        # 默认只监听本机；容器里用 RAG_API_HOST=0.0.0.0，端口映射只绑定宿主机的 127.0.0.1（见 docker-compose.yml）。
        host=os.environ.get("RAG_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("RAG_API_PORT", "8002")),
        workers=1,
        reload=False,
    )