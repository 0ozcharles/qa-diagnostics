# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28,<1"]
# ///

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import httpx


PROJECT_DIR = Path(__file__).resolve().parent
TOP_K = 5


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_dataset():
    path = PROJECT_DIR / "retrieval_eval.json"
    raw_dataset = path.read_bytes()
    dataset = json.loads(raw_dataset)

    if not isinstance(dataset.get("cases"), list):
        raise ValueError("评测集的 cases 必须是列表")

    corpus_path = (
        PROJECT_DIR
        / "data"
        / "corpora"
        / dataset["snapshot_id"]
        / "chunks.jsonl"
    )
    raw_chunks = corpus_path.read_bytes()
    actual_hash = hashlib.sha256(raw_chunks).hexdigest()

    if actual_hash != dataset["chunks_sha256"]:
        raise ValueError("语料哈希与评测集不一致，请检查版本或复制内容")

    chunks = [
        json.loads(line)
        for line in raw_chunks.decode("utf-8").splitlines()
        if line.strip()
    ]
    known_ids = {chunk["chunk_id"] for chunk in chunks}
    case_ids = set()

    for case in dataset["cases"]:
        case_id = case["case_id"]
        if case_id in case_ids:
            raise ValueError(f"案例编号重复：{case_id}")
        case_ids.add(case_id)

        if case["split"] not in {"dev", "test"}:
            raise ValueError(f"{case_id} 的 split 不正确")

        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError(f"{case_id} 缺少问题")

        groups = case["evidence_groups"]
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{case_id} 缺少证据组")

        for group in groups:
            if not isinstance(group, list) or not group:
                raise ValueError(f"{case_id} 存在空证据组")
            for chunk_id in group:
                if chunk_id not in known_ids:
                    raise ValueError(
                        f"{case_id} 引用了不存在的片段：{chunk_id}"
                    )

    return dataset, hashlib.sha256(raw_dataset).hexdigest(), known_ids


def search(client, question):
    started = perf_counter()
    response = client.post(
        "/search",
        json={"question": question, "top_k": TOP_K},
    )
    response.raise_for_status()
    data = response.json()
    elapsed = perf_counter() - started

    if data.get("status") != "ok":
        raise RuntimeError(f"检索服务没有成功返回：{data.get('status')}")

    return data, elapsed


def check_response(data, dataset, known_ids):
    metadata = data["index_metadata"]

    for key in ("snapshot_id", "chunks_sha256"):
        if metadata.get(key) != dataset[key]:
            raise ValueError(f"服务使用的 {key} 与评测集不一致")

    results = data["results"]
    if not isinstance(results, list) or len(results) > TOP_K:
        raise ValueError("检索结果格式或数量不正确")

    ids = [item["chunk_id"] for item in results]
    if len(ids) != len(set(ids)):
        raise ValueError("检索结果中出现重复片段")
    if not set(ids).issubset(known_ids):
        raise ValueError("服务返回了当前语料中不存在的片段")


def score_case(case, data, elapsed):
    ids = [item["chunk_id"] for item in data["results"]]
    retrieved = set(ids)
    groups = [set(group) for group in case["evidence_groups"]]
    relevant = set().union(*groups)

    ranks = [
        rank
        for rank, chunk_id in enumerate(ids, start=1)
        if chunk_id in relevant
    ]
    first_rank = min(ranks) if ranks else None
    group_hits = [bool(group & retrieved) for group in groups]

    return {
        "case_id": case["case_id"],
        "question": case["question"],
        "hit_at_1": bool(ids and ids[0] in relevant),
        "hit_at_5": bool(ranks),
        "complete_at_5": all(group_hits),
        "mrr_at_5": 1.0 / first_rank if first_rank else 0.0,
        "first_relevant_rank": first_rank,
        "missing_evidence_groups": [
            original_group
            for original_group, hit in zip(
                case["evidence_groups"], group_hits
            )
            if not hit
        ],
        "interface_elapsed_seconds": elapsed,
        "retrieval_response": data,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    dataset, dataset_hash, known_ids = load_dataset()
    cases = [
        case for case in dataset["cases"]
        if case["split"] == args.split
    ]
    if not cases:
        raise SystemExit("当前分组没有题目")

    now = datetime.now().astimezone()
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / (
        f"retrieval-eval-{args.split}-"
        f"{now.strftime('%Y%m%d-%H%M%S-%f')}.json"
    )

    report = {
        "status": "running",
        "created_at": now.isoformat(),
        "split": args.split,
        "top_k": TOP_K,
        "dataset_sha256": dataset_hash,
        "dataset": dataset,
        "planned_cases": len(cases),
        "warmup_excluded_from_metrics": True,
        "results": [],
    }
    current_case = "warmup"

    try:
        with httpx.Client(
            base_url="http://127.0.0.1:8002",
            timeout=60,
            trust_env=False,
        ) as client:
            # 预热一次，不计入命中率和耗时统计。
            warmup, _ = search(client, cases[0]["question"])
            check_response(warmup, dataset, known_ids)

            reference_metadata = warmup["index_metadata"]
            method = warmup["retrieval_method"]
            report["index_metadata"] = reference_metadata
            report["retrieval_method"] = method

            for case in cases:
                current_case = case["case_id"]
                data, elapsed = search(client, case["question"])
                check_response(data, dataset, known_ids)

                if (
                    data["index_metadata"] != reference_metadata
                    or data["retrieval_method"] != method
                ):
                    raise RuntimeError("评测过程中检索配置发生变化")

                row = score_case(case, data, elapsed)
                report["results"].append(row)
                save_json(report_path, report)

                complete = "找全" if row["complete_at_5"] else "未找全"
                rank = row["first_relevant_rank"] or "未命中"
                print(
                    f"{current_case} | 必需证据：{complete}"
                    f" | 首条相关排名：{rank}"
                    f" | 接口耗时：{elapsed:.3f}s"
                )

        rows = report["results"]
        summary = {
            metric: sum(row[metric] for row in rows) / len(rows)
            for metric in (
                "hit_at_1",
                "hit_at_5",
                "complete_at_5",
                "mrr_at_5",
                "interface_elapsed_seconds",
            )
        }
        report["summary"] = summary
        report["status"] = "completed"
        save_json(report_path, report)

        print(f"\n检索方法：{method}")
        print(f"Hit@1：{summary['hit_at_1']:.1%}")
        print(f"Hit@5：{summary['hit_at_5']:.1%}")
        print(f"完整证据命中率@5：{summary['complete_at_5']:.1%}")
        print(f"MRR@5：{summary['mrr_at_5']:.3f}")
        print(
            "平均接口耗时："
            f"{summary['interface_elapsed_seconds']:.3f}s"
        )
        print(f"报告：{report_path}")

    except Exception as exc:
        report["status"] = "error"
        report["failed_case_id"] = current_case
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        save_json(report_path, report)
        print(f"评测中断：{exc}")
        print(f"已有结果保存在：{report_path}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()