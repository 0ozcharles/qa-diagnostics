# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28,<1"]
# ///

import argparse
import json
import os
from datetime import datetime
from getpass import getpass
from time import perf_counter

import httpx

from evaluate_retrieval import (
    PROJECT_DIR,
    TOP_K,
    check_response,
    load_dataset,
    save_json,
    score_case,
    search,
)
from rag_answer import MODEL


from query_planner import plan_queries, merge_results


def merge_results(original, subsearches):
    """保留原问题首条、各子问题首条，再轮流补齐。"""
    sources = [original, *subsearches]
    selected = []
    seen = set()

    def add(source, position, reason):
        if len(selected) >= TOP_K:
            return
        if position >= len(source["results"]):
            return

        item = source["results"][position]
        chunk_id = item["chunk_id"]

        if chunk_id in seen:
            return

        seen.add(chunk_id)

        # 不把不同查询的相似度直接混作同一种排序分数。
        document = {
            key: value
            for key, value in item.items()
            if key not in {"rank", "score"}
        }
        selected.append({
            **document,
            "rank": len(selected) + 1,
            "selection_reason": reason,
            "retrieval_origin": {
                "query": source["query"],
                "rank": position + 1,
                "cosine_score": item.get("score"),
            },
        })

    add(original, 0, "original_top1")

    for source in subsearches:
        add(source, 0, "subquery_top1")

    for position in range(TOP_K):
        for source in sources:
            add(source, position, "round_robin")

    return {
        "status": "ok",
        "query": original["query"],
        "retrieval_method": "decompose_round_robin_v1",
        "top_k": TOP_K,
        "index_metadata": original["index_metadata"],
        "results": selected,
    }


def evaluate(case, data, elapsed):
    row = score_case(case, data, elapsed)

    # 新策略的时间包含模型规划，不能再叫纯检索接口耗时。
    row["strategy_elapsed_seconds"] = row.pop(
        "interface_elapsed_seconds"
    )
    row["returned_characters"] = sum(
        len(item["text"]) for item in data["results"]
    )
    return row


def summarize(rows, strategy):
    values = [row[strategy] for row in rows]
    fields = (
        "hit_at_1",
        "hit_at_5",
        "complete_at_5",
        "mrr_at_5",
        "strategy_elapsed_seconds",
        "returned_characters",
    )
    return {
        field: sum(row[field] for row in values) / len(values)
        for field in fields
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
    )
    args = parser.parse_args()

    dataset, dataset_hash, known_ids = load_dataset()
    cases = [
        case for case in dataset["cases"]
        if case["split"] == args.split
    ]
    if not cases:
        raise SystemExit("当前分组没有题目")

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        api_key = getpass(
            "DeepSeek API Key（输入不显示）："
        ).strip()
    if not api_key:
        raise SystemExit("没有提供 API Key")

    now = datetime.now().astimezone()
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / (
        f"retrieval-compare-{args.split}-"
        f"{now.strftime('%Y%m%d-%H%M%S-%f')}.json"
    )

    report = {
        "status": "running",
        "created_at": now.isoformat(),
        "split": args.split,
        "top_k": TOP_K,
        "dataset_sha256": dataset_hash,
        "dataset": dataset,
        "planner_model": MODEL,
        "timing_definition": (
            "原检索接口耗时 + 规划耗时 + 子查询接口耗时 + 合并耗时；"
            "不包含预热和报告写盘"
        ),
        "planned_cases": len(cases),
        "results": [],
    }
    current_case = "warmup"

    try:
        with (
            httpx.Client(
                base_url="http://127.0.0.1:8002",
                timeout=60,
                trust_env=False,
            ) as local_client,
            httpx.Client(
                base_url="https://api.deepseek.com",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=httpx.Timeout(120, connect=15),
            ) as model_client,
        ):
            warmup, _ = search(local_client, cases[0]["question"])
            check_response(warmup, dataset, known_ids)

            if warmup["retrieval_method"] != "dense_cosine_exact":
                raise ValueError(
                    "当前 /search 已不是原始向量检索，无法作为本轮基线"
                )

            reference_metadata = warmup["index_metadata"]
            report["index_metadata"] = reference_metadata

            def checked_search(question):
                data, elapsed = search(local_client, question)
                check_response(data, dataset, known_ids)
                if (
                    data["index_metadata"] != reference_metadata
                    or data["retrieval_method"] != "dense_cosine_exact"
                ):
                    raise RuntimeError("评测过程中检索配置发生变化")
                return data, elapsed

            for case in cases:
                current_case = case["case_id"]
                print(
                    f"\n{current_case}：正在检索并规划子问题……",
                    flush=True,
                )

                original, original_seconds = checked_search(
                    case["question"]
                )
                entry = {
                    "case_id": current_case,
                    "baseline": evaluate(
                        case, original, original_seconds
                    ),
                    "planner": {},
                    "subsearches": [],
                }
                report["results"].append(entry)

                # finally 保存原始模型返回，包括解析失败时的返回。
                try:
                    plan = plan_queries(
                        model_client,
                        case["question"],
                        entry["planner"],
                    )
                finally:
                    save_json(report_path, report)

                subsearches = []
                subsearch_seconds = 0.0

                for query in plan["queries"]:
                    data, elapsed = checked_search(query)
                    subsearches.append(data)
                    subsearch_seconds += elapsed
                    entry["subsearches"].append({
                        "query": query,
                        "interface_elapsed_seconds": elapsed,
                        "response": data,
                    })
                    save_json(report_path, report)

                merge_started = perf_counter()
                merged = merge_results(original, subsearches)
                merge_seconds = perf_counter() - merge_started

                total_seconds = (
                    original_seconds
                    + entry["planner"]["elapsed_seconds"]
                    + subsearch_seconds
                    + merge_seconds
                )
                entry["decomposed"] = evaluate(
                    case, merged, total_seconds
                )
                entry["local_search_calls"] = 1 + len(subsearches)
                entry["merge_seconds"] = merge_seconds
                save_json(report_path, report)

                before = entry["baseline"]["complete_at_5"]
                after = entry["decomposed"]["complete_at_5"]

                print(f"规划：{plan['mode']}；{plan['reason']}")
                for index, query in enumerate(plan["queries"], 1):
                    print(f"  子问题 {index}：{query}")
                print(
                    f"完整证据：{'找全' if before else '未找全'}"
                    f" → {'找全' if after else '未找全'}"
                )
                print(
                    f"策略耗时：{original_seconds:.3f}s"
                    f" → {total_seconds:.3f}s"
                )

        rows = report["results"]
        baseline = summarize(rows, "baseline")
        decomposed = summarize(rows, "decomposed")

        improved = [
            row["case_id"] for row in rows
            if not row["baseline"]["complete_at_5"]
            and row["decomposed"]["complete_at_5"]
        ]
        regressed = [
            row["case_id"] for row in rows
            if row["baseline"]["complete_at_5"]
            and not row["decomposed"]["complete_at_5"]
        ]

        usages = [
            row["planner"]["api_response"].get("usage") or {}
            for row in rows
        ]
        usage_totals = {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            values = [usage.get(field) for usage in usages]
            usage_totals[field] = (
                sum(values)
                if all(isinstance(value, int) for value in values)
                else None
            )

        report["summary"] = {
            "baseline": baseline,
            "decomposed": decomposed,
            "improved_cases": improved,
            "regressed_cases": regressed,
            "planner_calls": len(rows),
            "planner_usage": usage_totals,
        }
        report["status"] = "completed"
        save_json(report_path, report)

        print("\n对比完成")
        print(
            "完整证据命中率@5："
            f"{baseline['complete_at_5']:.1%}"
            f" → {decomposed['complete_at_5']:.1%}"
        )
        print(f"改善的题目：{improved}")
        print(f"退步的题目：{regressed}")
        print(
            "平均策略耗时："
            f"{baseline['strategy_elapsed_seconds']:.3f}s"
            f" → {decomposed['strategy_elapsed_seconds']:.3f}s"
        )
        print(f"拆解模型调用：{len(rows)} 次")
        print(f"报告：{report_path}")

    except Exception as exc:
        report["status"] = "error"
        report["failed_case_id"] = current_case
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        save_json(report_path, report)
        print(f"\n本轮中断：{exc}")
        print(f"已有记录：{report_path}")
        print("没有自动重试；先检查错误记录。")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()