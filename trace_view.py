"""问答运行记录的精简视图，供诊断 Agent 读取。

完整记录里同一段原文会出现三四次（检索结果、original、sources、请求正文），
原始 API 响应也整段保存。完整记录超过 DeerFlow read_file 的 5 万字符上限时会被截断，
Agent 只能用 grep / read_file 分段翻找，实测 5/62 次诊断因此耗尽 LangGraph 100 步上限。

精简视图只保留诊断需要的信息，每段原文只出现一次：
- 检索结果保留原文；
- 实际模型输入从请求正文解析，列出每个 Sx 对应的 chunk_id；
  只有当输入原文与同一 chunk_id 的检索原文不一致（或该片段不在检索结果中）时才附上原文；
- 原始 API 响应只保留 finish_reason 与用量。
"""

from __future__ import annotations

import json

RESULT_FIELDS = ("rank", "chunk_id", "section", "source_url", "score", "signals", "text")
RUN_FIELDS = (
    "run_id", "created_at", "query", "status", "retrieval_mode", "citation_check",
    "first_attempt_check", "failed_stage", "error", "http_status", "answer",
    "generation_elapsed_seconds", "total_elapsed_seconds",
)
IDENTICAL_NOTE = (
    "model_input 中没有 text 的条目，原文与 retrieval.results 里同一 chunk_id 的 text 逐字相同；"
    "有 text 的条目表示输入原文与检索原文不一致，或该片段不在检索结果中。"
)


def _model_input(report: dict) -> tuple[list[dict] | None, str | None, dict | None]:
    """从实际请求正文解析模型输入：(sources 列表, 系统提示, 生成参数)。没有请求时返回 None。"""
    request = report.get("request")
    if not isinstance(request, dict):
        return None, None, None
    messages = request.get("messages") or []
    system = next((m.get("content") for m in messages if m.get("role") == "system"), None)
    user = next((m.get("content") for m in messages if m.get("role") == "user"), None)
    try:
        payload = json.loads(user) if isinstance(user, str) else {}
    except ValueError:
        payload = {}
    params = {k: request.get(k) for k in ("model", "temperature", "max_tokens") if k in request}
    return payload.get("sources"), system, params


def compact_trace(report: dict) -> dict:
    retrieval = report.get("retrieval") or {}
    results = retrieval.get("results") or []
    text_by_id = {r.get("chunk_id"): r.get("text") for r in results}
    chunk_by_source = {sid: s.get("chunk_id") for sid, s in (report.get("sources") or {}).items()}

    trace = {field: report.get(field) for field in RUN_FIELDS if field in report}
    trace["view"] = "compact"

    compact_retrieval = {
        k: retrieval.get(k)
        for k in ("status", "failed_step", "retrieval_method", "top_k", "index_metadata", "elapsed_seconds")
        if k in retrieval
    }
    compact_retrieval["results"] = [{k: r.get(k) for k in RESULT_FIELDS if k in r} for r in results]
    if report.get("retrieval_mode") == "enhanced":
        planner = retrieval.get("planner") or {}
        compact_retrieval["planner"] = planner.get("plan")
        original = retrieval.get("original") or {}
        compact_retrieval["original_query_chunk_ids"] = [r.get("chunk_id") for r in original.get("results", [])]
        compact_retrieval["subsearches"] = [
            {"query": s.get("query"), "chunk_ids": [r.get("chunk_id") for r in s.get("results", [])]}
            for s in retrieval.get("subsearches") or []
        ]
    trace["retrieval"] = compact_retrieval

    sources, system_prompt, params = _model_input(report)
    if sources is not None:
        model_input = []
        for source in sources:
            sid = source.get("source_id")
            chunk_id = chunk_by_source.get(sid)
            item = {"source_id": sid, "chunk_id": chunk_id, "section": source.get("section")}
            if chunk_id not in text_by_id or text_by_id[chunk_id] != source.get("text"):
                item["text"] = source.get("text")
            model_input.append(item)
        trace["model_input"] = {
            "note": IDENTICAL_NOTE,
            "generation_params": params,
            "system_prompt": system_prompt,
            "sources": model_input,
        }

    response = report.get("api_response")
    if isinstance(response, dict):
        choices = response.get("choices") or [{}]
        trace["api_response"] = {"finish_reason": choices[0].get("finish_reason"), "usage": response.get("usage")}

    trace["source_map"] = {
        sid: {"chunk_id": s.get("chunk_id"), "source_url": s.get("source_url")}
        for sid, s in (report.get("sources") or {}).items()
    }
    return trace
