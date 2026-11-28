from time import perf_counter

from query_planner import plan_queries, merge_results


def retrieve_with_trace(app, question, top_k, mode, trace):
    """执行检索，并把完整过程写入调用方提供的 trace。"""
    if mode not in {"fast", "enhanced"}:
        raise ValueError("retrieval_mode 必须是 fast 或 enhanced")

    trace.update({
        "status": "running",
        "query": question,
        "retrieval_mode": mode,
        "retrieval_method": app.retrieval_method,
        "top_k": top_k,
        "index_metadata": app.metadata,
        "planner": {},
        "subsearches": [],
        "local_search_calls": 0,
        "results": [],
    })

    started = perf_counter()
    step = "original_search"

    def local_search(query):
        search_started = perf_counter()
        trace["local_search_calls"] += 1

        # 直接调用进程内的检索函数，不请求自己的 HTTP 接口。
        results = app.retrieve(query, top_k=top_k)

        return {
            "status": "ok",
            "query": query,
            "retrieval_method": app.retrieval_method,
            "top_k": top_k,
            "index_metadata": app.metadata,
            "elapsed_seconds": perf_counter() - search_started,
            "results": results,
        }

    try:
        original = local_search(question)
        trace["original"] = original

        if mode == "fast":
            trace.update(original)
        else:
            step = "planning"
            plan = plan_queries(
                app.client,
                question,
                trace["planner"],
            )

            step = "subsearch"
            for query in plan["queries"]:
                trace["subsearches"].append(local_search(query))

            step = "merge"
            merged = merge_results(
                original,
                trace["subsearches"],
                top_k=top_k,
            )
            trace.update(merged)

        trace["status"] = "ok"

    except Exception:
        trace["status"] = "error"
        trace["failed_step"] = step
        raise

    finally:
        # 增强模式下，此时间包含规划、子查询和合并。
        trace["elapsed_seconds"] = round(
            perf_counter() - started, 4
        )


def summarize_usage(report):
    """分别统计规划和回答用量；未返回用量时不冒充零消耗。"""
    planner = report.get("retrieval", {}).get("planner") or {}

    planning_usage = (
        planner.get("api_response") or {}
    ).get("usage")
    generation_usage = (
        report.get("api_response") or {}
    ).get("usage")

    active_usages = []

    if planner.get("request"):
        active_usages.append(planning_usage)

    if report.get("generation_call_attempted"):
        active_usages.append(generation_usage)

    repair = report.get("repair")
    repair_usage = ((repair or {}).get("api_response") or {}).get("usage")
    if repair:
        active_usages.append(repair_usage)

    totals = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [
            usage.get(field) if isinstance(usage, dict) else None
            for usage in active_usages
        ]
        totals[field] = (
            sum(values)
            if all(isinstance(value, int) for value in values)
            else None
        )

    return {
        "planning": planning_usage,
        "generation": generation_usage,
        "repair": repair_usage,
        "total": totals,
        "model_calls_attempted": len(active_usages),
    }