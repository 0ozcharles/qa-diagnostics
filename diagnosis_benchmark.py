# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==2.5.4",
#     "sentence-transformers==6.2.0",
#     "transformers==5.20.2",
#     "torch==2.14.1",
#     "httpx>=0.28,<1",
#     "jieba==0.42.1",
#     "pydantic>=2,<3",
# ]
# ///
"""诊断 Agent 量化评测：分类准不准、能不能修好、会不会误报。

三步，标签与运行记录分开存放（experiments/ 下），诊断 Agent 的工具只能读到 reports/ 里的问答记录：

    # 1) 组装评测用例（会调用 DeepSeek 跑故障注入的问答，约 35 次生成 + 35 次裁判）
    DEEPSEEK_API_KEY=... uv run diagnosis_benchmark.py build \\
        --answer-report reports/answer-eval-all-20261108-203229.json

    # 2) 批量诊断（需要先启动 rag_api.py:8002 和 DeerFlow:8001；登录一次，逐题调用诊断 Agent）
    DEEPSEEK_API_KEY=... uv run diagnosis_benchmark.py run experiments/diagnosis-bench-<时间>

    # 3) 汇总指标（不调用任何接口）
    uv run diagnosis_benchmark.py report experiments/diagnosis-bench-<时间>

用例三类：
- control：原本答对、证据齐全的真实运行，真值 no_issue —— 衡量误报；
- injected：受控故障注入，真值由构造决定 ——
    retrieval_miss：从检索候选中剔除一组标注证据；
    context_loss：检索正常取到证据，但在拼接模型输入时丢掉它；
- natural：答案评测里真实失败的运行，标签来自规则归因（依赖尚未人工复核的标注证据，只作参考）。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from getpass import getpass
from pathlib import Path
from time import perf_counter

PROJECT_DIR = Path(__file__).resolve().parent
TOP_K = 5
TRUTH_CLASSES = ("retrieval_miss", "context_loss", "no_issue")
PREDICTED_CLASSES = (
    "retrieval_miss", "context_loss", "answer_conflict", "unsupported_claim",
    "no_issue", "unknown", "invalid",
)
# 规则归因 → 诊断 Agent 的期望输出。over_abstention 在 Agent 的主问题分类里没有对应项，只看拒答判断。
NATURAL_EXPECTATIONS = {
    "retrieval_miss": {"primary_issue": "retrieval_miss"},
    "over_abstention": {"original_abstention": "unreasonable"},
}
LEAK_MARKERS = ("experiments", "diagnosis-bench", "cases.json", "manifest.json", "ground_truth")


# ---------------------------------------------------------------------------
# 纯函数（有单测）
# ---------------------------------------------------------------------------

def interleave_by_category(rows: list[dict], rng: random.Random) -> list[dict]:
    """按题型轮流取，保证每类注入都覆盖不同题型。"""
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["case_id"]):
        groups[row["category"]].append(row)
    for items in groups.values():
        rng.shuffle(items)
    ordered = []
    categories = sorted(groups)
    while any(groups[c] for c in categories):
        for c in categories:
            if groups[c]:
                ordered.append(groups[c].pop())
    return ordered


def injection_holds(kind: str, retrieved: set[str], prompted: set[str], targets: set[str]) -> bool:
    """核对注入确实生效：retrieval_miss 检索里没有目标；context_loss 检索里有、输入里没有。"""
    if kind == "retrieval_miss":
        return not (retrieved & targets) and not (prompted & targets)
    if kind == "context_loss":
        return bool(retrieved & targets) and not (prompted & targets)
    raise ValueError(kind)


def leak_suspected(state: dict) -> bool:
    """Agent 的任何工具调用参数里出现实验目录或标签文件名，就视为可能偷看了答案。"""
    for message in state.get("messages", []):
        for call in message.get("tool_calls") or []:
            text = json.dumps(call.get("args") or {}, ensure_ascii=False)
            if any(marker in text for marker in LEAK_MARKERS):
                return True
    return False


def tool_usage(state: dict) -> dict:
    calls = Counter()
    tokens = {"input": 0, "output": 0, "reported": False}
    for message in state.get("messages", []):
        for call in message.get("tool_calls") or []:
            calls[call.get("name", "?")] += 1
        usage = message.get("usage_metadata") or (message.get("response_metadata") or {}).get("token_usage")
        if isinstance(usage, dict):
            tokens["input"] += usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
            tokens["output"] += usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
            tokens["reported"] = True
    return {"calls": dict(calls), "total_calls": sum(calls.values()), "tokens": tokens}


def target_recovered(diagnosis: dict, quote_checks: dict, targets: set[str], kind: str) -> bool:
    """修正答案是否引用了被注入丢失的目标片段（引用原文须与工具返回逐字一致）。

    retrieval_miss 的目标不在历史检索里，只能来自补充检索；context_loss 的目标在历史检索里，两种来源都算。
    """
    used = set(re.findall(r"\[(E[1-9][0-9]*)\]", diagnosis.get("corrected_answer", "")))
    for evidence in diagnosis.get("evidence", []):
        if evidence["chunk_id"] not in targets or evidence["ref"] not in used:
            continue
        if not quote_checks.get(evidence["ref"], False):
            continue
        if kind == "retrieval_miss" and evidence["origin"] != "supplemental":
            continue
        return True
    return False


def final_outcome(correction_status: str | None, original_outcome: str, judged_verdict: str | None) -> str:
    """诊断之后用户最终拿到的答案的结果。"""
    if correction_status == "answered":
        return judged_verdict or "judge_error"
    if correction_status == "unchanged":
        return original_outcome
    if correction_status == "insufficient_evidence":
        return "refused"
    return "invalid"


def is_loop_limit(runtime_text: str) -> bool:
    return "Recursion limit" in runtime_text and "GRAPH_RECURSION_LIMIT" in runtime_text


def loop_limit_result(key: str, elapsed: float | None) -> dict:
    return {
        "key": key, "status": "loop_limit", "elapsed_seconds": elapsed,
        "tools": {"calls": {}, "total_calls": None, "tokens": {"input": 0, "output": 0, "reported": False}},
        "leak_suspected": False,
    }


def predicted_issue(result: dict) -> str:
    if result.get("status") != "ok":
        return "invalid"
    return result["diagnosis"]["primary_issue"]


def classification_metrics(pairs: list[tuple[str, str]]) -> dict:
    """pairs = [(真值, 预测)]。返回准确率、混淆矩阵、逐类精确率 / 召回率。"""
    if not pairs:
        return {"n": 0}
    confusion = {t: Counter() for t in TRUTH_CLASSES}
    for truth, pred in pairs:
        confusion[truth][pred] += 1
    per_class = {}
    for c in TRUTH_CLASSES:
        tp = confusion[c][c]
        support = sum(confusion[c].values())
        predicted = sum(confusion[t][c] for t in TRUTH_CLASSES)
        per_class[c] = {
            "support": support,
            "recall": tp / support if support else None,
            "precision": tp / predicted if predicted else None,
        }
    return {
        "n": len(pairs),
        "accuracy": sum(t == p for t, p in pairs) / len(pairs),
        "confusion": {t: dict(confusion[t]) for t in TRUTH_CLASSES},
        "per_class": per_class,
    }


def format_stats(results: list[dict]) -> dict | None:
    """格式修正前后的合规率。旧版结果没有 format 字段时返回 None。"""
    with_fmt = [r for r in results if "format" in r]
    if not with_fmt:
        return None
    n = len(results)
    return {
        "n": n,
        "strict_valid": sum(r["format"]["strict_valid"] for r in with_fmt) / n,
        "valid_after_extraction": sum(
            r["format"]["strict_valid"] or (r["format"]["extracted"] and r["format"]["first_error"] is None)
            for r in with_fmt) / n,
        "repair_attempts": sum(r["format"]["repaired"] for r in with_fmt),
        "repair_success": sum(bool(r["format"].get("repair_valid")) for r in with_fmt),
        "valid_final": sum(r["status"] == "ok" for r in results) / n,
    }


def share(items, pred):
    items = list(items)
    return sum(1 for x in items if pred(x)) / len(items) if items else None


# ---------------------------------------------------------------------------
# build：组装用例
# ---------------------------------------------------------------------------

def original_outcome_of(report: dict, case: dict, judge) -> str:
    if report.get("status") != "ok":
        return "pipeline_error"
    answer = report.get("answer") or {}
    if answer.get("status") == "insufficient_evidence":
        return "false_refusal"
    return judge(case, answer.get("answer", ""))


def build(args):
    import httpx

    from evaluate_answers import gold_evidence, judge_answer
    from rag_answer import MODEL
    from rag_chat import RAGApp  # noqa: F401  (确保依赖可用)
    from retrieval_experiment import ExperimentRAG

    class InjectableRAG(ExperimentRAG):
        dropped_chunk_ids = frozenset()

        def select_prompt_sources(self, results):
            return [r for r in results if r["chunk_id"] not in self.dropped_chunk_ids]

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases_by_id = {c["case_id"]: c for c in dataset["cases"]}
    answer_report = json.loads(args.answer_report.read_text(encoding="utf-8"))
    rows = answer_report["rows"][args.config]
    method, mode = args.config.split(":")

    eligible = [
        r for r in rows
        if r["answerable"] and r["outcome"] == "correct" and r["retrieval_complete"]
        and r["status"] == "ok" and not r.get("repaired")
    ]
    rng = random.Random(args.seed)
    pool = interleave_by_category(eligible, rng)
    need = args.n_control + args.n_miss + args.n_loss
    if len(pool) < need:
        raise SystemExit(f"可用的正确运行只有 {len(pool)} 条，少于所需 {need} 条")

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip() or getpass("DeepSeek API Key（输入不显示）：").strip()
    app = InjectableRAG(api_key, retrieval_method=method)
    app.retrieval_method = method
    chunk_by_id = {c["chunk_id"]: c for c in app.chunks}

    bench_dir = PROJECT_DIR / "experiments" / f"diagnosis-bench-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    bench_dir.mkdir(parents=True, exist_ok=False)
    cases_path = bench_dir / "cases.json"
    bench = {
        "created_at": datetime.now().astimezone().isoformat(),
        "answer_report": args.answer_report.name,
        "config": args.config,
        "seed": args.seed,
        "dataset": args.dataset.name,
        "index_metadata": app.metadata,
        "cases": [],
    }

    def save():
        cases_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")

    def base(row, kind):
        case = cases_by_id[row["case_id"]]
        return {
            "kind": kind,
            "case_id": row["case_id"],
            "split": case.get("split"),
            "category": case.get("category"),
            "question": case["question"],
        }

    # control：直接复用答案评测里的真实运行，不产生新调用。
    for row in pool[: args.n_control]:
        bench["cases"].append({
            **base(row, "control"),
            "key": f"control-{row['case_id']}",
            "run_id": row["run_id"],
            "report_path": row["report_path"],
            "truth": {"primary_issue": "no_issue", "target_chunk_ids": []},
            "original_outcome": row["outcome"],
        })
    remaining = pool[args.n_control:]
    save()

    with httpx.Client(
        base_url="https://api.deepseek.com",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(120.0, connect=15.0),
    ) as judge_client:
        def judge(case, answer_text):
            try:
                return judge_answer(judge_client, MODEL, case["question"], gold_evidence(case, chunk_by_id), answer_text)["judgement"]["verdict"]
            except Exception as exc:  # noqa: BLE001
                print(f"  裁判失败：{type(exc).__name__}")
                return "judge_error"

        try:
            for kind, n in (("retrieval_miss", args.n_miss), ("context_loss", args.n_loss)):
                made = 0
                while made < n and remaining:
                    row = remaining.pop(0)
                    case = cases_by_id[row["case_id"]]
                    targets = set(rng.choice(case["evidence_groups"]))
                    app.excluded_chunk_ids = frozenset(targets) if kind == "retrieval_miss" else frozenset()
                    app.dropped_chunk_ids = frozenset(targets) if kind == "context_loss" else frozenset()
                    try:
                        report = app.ask(case["question"], top_k=TOP_K, retrieval_mode=mode)
                    finally:
                        app.excluded_chunk_ids = frozenset()
                        app.dropped_chunk_ids = frozenset()

                    retrieved = {r["chunk_id"] for r in report.get("retrieval", {}).get("results", [])}
                    prompted = {s["chunk_id"] for s in (report.get("sources") or {}).values()}
                    if not injection_holds(kind, retrieved, prompted, targets):
                        print(f"{kind:>15} | {row['case_id']} | 注入未生效，换下一题")
                        continue

                    outcome = original_outcome_of(report, case, judge)
                    bench["cases"].append({
                        **base(row, "injected"),
                        "key": f"{kind}-{row['case_id']}",
                        "run_id": report["run_id"],
                        "report_path": report["report_path"],
                        "truth": {
                            "primary_issue": kind,
                            "target_chunk_ids": sorted(targets),
                            "mechanism": "exclude_from_retrieval" if kind == "retrieval_miss" else "drop_from_model_input",
                        },
                        "original_outcome": outcome,
                    })
                    made += 1
                    save()
                    print(f"{kind:>15} | {row['case_id']} | 原回答：{outcome}")
                if made < n:
                    print(f"注意：{kind} 只构造了 {made}/{n} 条")
        finally:
            app.close()

    # natural：答案评测里所有失败运行（各配置），标签来自规则归因。
    for config, config_rows in answer_report["rows"].items():
        for row in config_rows:
            if not row.get("failure"):
                continue
            case = cases_by_id[row["case_id"]]
            bench["cases"].append({
                **base(row, "natural"),
                "key": f"natural-{config.replace(':', '_')}-{row['case_id']}",
                "config": config,
                "run_id": row["run_id"],
                "report_path": row["report_path"],
                "truth": {"rule_failure": row["failure"], "label_source": "rule_attribution",
                          "target_chunk_ids": sorted({c for g in case["evidence_groups"] for c in g})},
                "original_outcome": row["outcome"],
            })
    save()
    counts = Counter(c["kind"] if c["kind"] != "injected" else c["truth"]["primary_issue"] for c in bench["cases"])
    print(f"\n用例：{dict(counts)}\n已保存：{cases_path}")


# ---------------------------------------------------------------------------
# run：批量诊断
# ---------------------------------------------------------------------------

def load_chunk_by_id(snapshot_id: str) -> dict:
    """按构造用例时记录的语料版本读取片段，版本不存在就直接报错。"""
    path = PROJECT_DIR / "data" / "corpora" / snapshot_id / "chunks.jsonl"
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {c["chunk_id"]: c for c in chunks}


def preflight(httpx):
    for name, url in (("rag_api", "http://127.0.0.1:8002/health"), ("DeerFlow", "http://127.0.0.1:8001/")):
        try:
            httpx.get(url, timeout=5.0, trust_env=False)
        except httpx.HTTPError:
            raise SystemExit(f"{name} 没有启动（{url}），请先启动再运行") from None


def run(args):
    import httpx

    import diagnose_run as dr
    from evaluate_answers import gold_evidence, judge_answer
    from rag_answer import MODEL
    from uuid import UUID

    bench = json.loads((args.bench_dir / "cases.json").read_text(encoding="utf-8"))
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases_by_id = {c["case_id"]: c for c in dataset["cases"]}
    chunk_by_id = load_chunk_by_id(bench["index_metadata"]["snapshot_id"])

    runs_dir = runs_dir_for(args.bench_dir, args.tag)
    todo = [c for c in bench["cases"] if not (runs_dir / c["key"] / "result.json").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"待诊断 {len(todo)} 条（已完成的会跳过）")
    if not todo:
        return

    preflight(httpx)
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip() or getpass("DeepSeek API Key（裁判用，输入不显示）：").strip()
    username = os.environ.get("DEERFLOW_USERNAME", "").strip() or input("DeerFlow 登录邮箱：").strip()
    password = getpass("DeerFlow 登录密码：")

    with dr.deerflow_client(args.agent_timeout) as agent_client, httpx.Client(
        base_url="https://api.deepseek.com",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(120.0, connect=15.0),
    ) as judge_client:
        dr.deerflow_login(agent_client, username, password)
        del password

        for case in todo:
            folder = runs_dir / case["key"]
            folder.mkdir(parents=True, exist_ok=True)
            run_id = UUID(case["run_id"])
            prompt = dr.build_prompt(run_id)
            (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
            started = perf_counter()
            try:
                state, raw, thread_id = dr.run_agent(agent_client, prompt, folder)
            except Exception as exc:  # noqa: BLE001
                error = {"type": type(exc).__name__, "message": str(exc)[:500]}
                dr.save_json(folder / "error.json", error)
                runtime = folder / "runtime_response.txt"
                if is_loop_limit(runtime.read_text(encoding="utf-8") if runtime.exists() else ""):
                    # 超过 LangGraph 步数上限是 Agent 自身的失败，计入结果，不重试
                    dr.save_json(folder / "result.json", loop_limit_result(case["key"], perf_counter() - started))
                    print(f"{case['key']:>32} | Agent 超过步数上限（计为失败）")
                else:  # 网络 / 超时：不写 result.json，下次续跑会重做
                    print(f"{case['key']:>32} | Agent 调用失败：{type(exc).__name__}（续跑时重做）")
                continue
            (folder / "raw_answer.txt").write_text(raw, encoding="utf-8")

            def parse(text):
                body, extracted = dr.extract_json_object(text)
                try:
                    return dr.Diagnosis.model_validate_json(body), extracted, None
                except Exception as exc:  # noqa: BLE001
                    return None, extracted, exc

            diagnosis, extracted, error = parse(raw)
            fmt = {"strict_valid": diagnosis is not None and not extracted, "extracted": extracted,
                   "first_error": None if error is None else f"{type(error).__name__}: {str(error)[:300]}",
                   "repaired": False}
            if diagnosis is None and args.repair:
                # 格式修正：在同一线程里把校验错误交还 Agent，只追加一轮。
                fmt["repaired"] = True
                try:
                    state2, raw2, _ = dr.run_agent(
                        agent_client, dr.SCHEMA_REPAIR_PROMPT.format(error=str(error)[:800]),
                        folder, thread_id=thread_id, tag="-repair",
                    )
                    (folder / "raw_answer-repair.txt").write_text(raw2, encoding="utf-8")
                    diagnosis, _, error = parse(raw2)
                    if diagnosis is not None:
                        state = state2  # 线程状态是累积的，包含第一轮的全部工具消息
                except Exception as exc:  # noqa: BLE001
                    runtime = folder / "runtime_response-repair.txt"
                    loop = runtime.exists() and is_loop_limit(runtime.read_text(encoding="utf-8"))
                    fmt["repair_error"] = "loop_limit" if loop else f"{type(exc).__name__}: {str(exc)[:200]}"
                fmt["repair_valid"] = diagnosis is not None
            elapsed = perf_counter() - started

            result = {
                "key": case["key"],
                "elapsed_seconds": round(elapsed, 3),
                "tools": tool_usage(state),
                "leak_suspected": leak_suspected(state),
                "format": fmt,
            }
            if diagnosis is None:  # 输出不符合 Schema 是 Agent 自身的失败，计入结果
                result.update(status="schema_error", error=f"{type(error).__name__}: {str(error)[:300]}")
            else:
                history, searches = dr.collect_tool_evidence(state, run_id)
                validation = dr.validate_result(diagnosis, run_id, history, searches, None)
                d = diagnosis.model_dump(mode="json")
                targets = set(case["truth"].get("target_chunk_ids", []))
                verdict = None
                if d["correction_status"] == "answered":
                    try:
                        verdict = judge_answer(
                            judge_client, MODEL, case["question"],
                            gold_evidence(cases_by_id[case["case_id"]], chunk_by_id), d["corrected_answer"],
                        )["judgement"]["verdict"]
                    except Exception as exc:  # noqa: BLE001
                        print(f"  裁判失败：{type(exc).__name__}")
                result.update(
                    status="ok",
                    diagnosis=d,
                    checks=validation["checks"],
                    quote_checks=validation["quote_checks"],
                    target_recovered=(
                        target_recovered(d, validation["quote_checks"], targets,
                                         case["truth"].get("primary_issue", "context_loss"))
                        if targets else None
                    ),
                    corrected_verdict=verdict,
                    final_outcome=final_outcome(d["correction_status"], case["original_outcome"], verdict),
                )
            dr.save_json(folder / "result.json", result)
            pred = predicted_issue(result)
            truth = case["truth"].get("primary_issue") or case["truth"].get("rule_failure")
            print(f"{case['key']:>32} | 真值 {truth:<15} | 诊断 {pred:<17} | 最终 {result.get('final_outcome', '-'):<14} | {elapsed:.0f}s")


# ---------------------------------------------------------------------------
# report：汇总
# ---------------------------------------------------------------------------

def runs_dir_for(bench_dir: Path, tag: str | None) -> Path:
    return bench_dir / ("runs" if not tag else f"runs-{tag}")


def load_results(bench_dir: Path, tag: str | None = None):
    bench = json.loads((bench_dir / "cases.json").read_text(encoding="utf-8"))
    pairs = []
    for case in bench["cases"]:
        folder = runs_dir_for(bench_dir, tag) / case["key"]
        result = None
        if (folder / "result.json").exists():
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        elif (folder / "runtime_response.txt").exists() and is_loop_limit(
            (folder / "runtime_response.txt").read_text(encoding="utf-8")
        ):
            result = loop_limit_result(case["key"], None)
        pairs.append((case, result))
    return bench, pairs


def summarize(pairs) -> dict:
    from retrieval_metrics import percentile

    done = [(c, r) for c, r in pairs if r is not None]
    labeled = [(c, r) for c, r in done if c["kind"] in ("control", "injected")]
    injected = [(c, r) for c, r in labeled if c["kind"] == "injected"]
    controls = [(c, r) for c, r in labeled if c["kind"] == "control"]
    natural = [(c, r) for c, r in done if c["kind"] == "natural"]
    ok = [r for _, r in done if r["status"] == "ok"]

    by_kind = {}
    for kind in ("retrieval_miss", "context_loss"):
        items = [(c, r) for c, r in injected if c["truth"]["primary_issue"] == kind]
        by_kind[kind] = {
            "n": len(items),
            "detected": share(items, lambda x: predicted_issue(x[1]) not in ("no_issue", "invalid")),
            "correct_class": share(items, lambda x: predicted_issue(x[1]) == kind),
            "target_recovered": share(items, lambda x: bool(x[1].get("target_recovered"))),
            "before_correct": share(items, lambda x: x[0]["original_outcome"] == "correct"),
            "after_correct": share(items, lambda x: x[1].get("final_outcome") == "correct"),
        }

    natural_rows = []
    for c, r in natural:
        expect = NATURAL_EXPECTATIONS.get(c["truth"]["rule_failure"])
        agrees = None
        if expect and r["status"] == "ok":
            agrees = all(r["diagnosis"].get(k) == v for k, v in expect.items())
        elif expect:
            agrees = False
        natural_rows.append({
            "key": c["key"], "case_id": c["case_id"], "rule_failure": c["truth"]["rule_failure"],
            "predicted": predicted_issue(r),
            "abstention": (r.get("diagnosis") or {}).get("original_abstention"),
            "final_outcome": r.get("final_outcome"), "agrees_with_rule": agrees,
        })

    elapsed = [r["elapsed_seconds"] for _, r in done if r["elapsed_seconds"] is not None]
    with_tools = [r for _, r in done if r["tools"]["total_calls"] is not None]
    tokens = [r["tools"]["tokens"] for _, r in done if r["tools"]["tokens"]["reported"]]
    return {
        "planned": len(pairs),
        "completed": len(done),
        "classification": classification_metrics(
            [(c["truth"]["primary_issue"], predicted_issue(r)) for c, r in labeled]
        ),
        # 只看输出合规的诊断：把"格式 / 步数失败"与"判断错误"分开
        "classification_valid_only": classification_metrics(
            [(c["truth"]["primary_issue"], predicted_issue(r)) for c, r in labeled if r["status"] == "ok"]
        ),
        # 有效注入：注入后原回答确实不再正确。被剔除的证据若有冗余（其他片段也能回答），
        # 原回答仍然正确，此时诊断 no_issue 也说得通，真值存疑。
        "classification_effective": classification_metrics(
            [(c["truth"]["primary_issue"], predicted_issue(r)) for c, r in labeled
             if c["kind"] == "control" or c["original_outcome"] != "correct"]
        ),
        "status_counts": dict(Counter(r["status"] for _, r in done)),
        "format": format_stats([r for _, r in done]),
        "injected": by_kind,
        "controls": {
            "n": len(controls),
            "false_alarm": share(controls, lambda x: predicted_issue(x[1]) != "no_issue"),
            "still_correct_after": share(controls, lambda x: x[1].get("final_outcome") == "correct"),
        },
        "natural": {
            "n": len(natural),
            "agreement_with_rule": share([x for x in natural_rows if x["agrees_with_rule"] is not None],
                                         lambda x: x["agrees_with_rule"]),
            "fixed": share(natural_rows, lambda x: x["final_outcome"] == "correct"),
            "rows": natural_rows,
        },
        "reliability": {
            "schema_valid": share(done, lambda x: x[1]["status"] == "ok"),
            "quotes_verified": share(ok, lambda r: r["checks"].get("quotes_match_tool_results") is not False),
            "same_corpus_version": share(ok, lambda r: r["checks"].get("same_corpus_version") is True),
            "used_supplemental_search": share(ok, lambda r: r["checks"].get("supplemental_tool_result_available") is True),
            "leak_suspected": sum(1 for _, r in done if r["leak_suspected"]),
        },
        "cost": {
            "elapsed_p50_s": percentile(elapsed, 50) if elapsed else None,
            "elapsed_p95_s": percentile(elapsed, 95) if elapsed else None,
            "avg_tool_calls": sum(r["tools"]["total_calls"] for r in with_tools) / len(with_tools) if with_tools else None,
            "avg_input_tokens": sum(t["input"] for t in tokens) / len(tokens) if tokens else None,
            "avg_output_tokens": sum(t["output"] for t in tokens) / len(tokens) if tokens else None,
        },
    }


def render(bench, s) -> str:
    def pct(v):
        return "—" if v is None else f"{v:.1%}"

    cls = s["classification"]
    lines = [
        "# 诊断 Agent 量化评测",
        "",
        f"- 用例来源：`{bench['answer_report']}`（配置 `{bench['config']}`），随机种子 {bench['seed']}",
        f"- 完成 {s['completed']}/{s['planned']} 条；诊断 Agent 与裁判均为 DeepSeek，"
        "\"修正后答对\"由与答案评测相同的 LLM 裁判判定",
        "",
        "## 1. 主问题分类（受控用例，真值由构造决定）",
        "",
    ]
    if cls.get("n"):
        lines += [f"准确率 **{pct(cls['accuracy'])}**（n={cls['n']}）", "",
                  "| 真值 \\ 诊断 | " + " | ".join(PREDICTED_CLASSES) + " | 召回率 | 精确率 |",
                  "|---" * (len(PREDICTED_CLASSES) + 3) + "|"]
        for t in TRUTH_CLASSES:
            row = cls["confusion"][t]
            pc = cls["per_class"][t]
            lines.append(f"| {t} (n={pc['support']}) | " + " | ".join(str(row.get(p, 0)) for p in PREDICTED_CLASSES)
                         + f" | {pct(pc['recall'])} | {pct(pc['precision'])} |")
    sc = s["status_counts"]
    v, e = s["classification_valid_only"], s["classification_effective"]
    lines += ["",
              f"- 诊断状态：{sc}（schema_error = 输出不符合 Schema；loop_limit = 超过 LangGraph 100 步上限）",
              f"- 只看输出合规的诊断：准确率 {pct(v.get('accuracy'))}（n={v.get('n', 0)}）",
              *([f"- 输出合规率：首次原样合规 {pct(s['format']['strict_valid'])} → 去掉代码围栏 / 前后说明后 "
                 f"{pct(s['format']['valid_after_extraction'])} → 同线程格式修正后 {pct(s['format']['valid_final'])}"
                 f"（修正 {s['format']['repair_attempts']} 次，成功 {s['format']['repair_success']} 次；"
                 "步数超限的诊断计入分母）"] if s.get("format") else []),
              f"- 只看有效注入（注入后原回答确实出错）+ 对照组：准确率 {pct(e.get('accuracy'))}（n={e.get('n', 0)}）"]
    lines += ["", "## 2. 注入故障：发现与修复", "",
              "| 故障 | n | 发现故障 | 分类正确 | 修正答案引用了丢失片段 | 修复前答对 | 修复后答对 |",
              "|---|---|---|---|---|---|---|"]
    for kind, v in s["injected"].items():
        lines.append(f"| {kind} | {v['n']} | {pct(v['detected'])} | {pct(v['correct_class'])} | "
                     f"{pct(v['target_recovered'])} | {pct(v['before_correct'])} | {pct(v['after_correct'])} |")
    c = s["controls"]
    lines += ["", "## 3. 误报（原本答对的运行）", "",
              f"- n={c['n']}；误报率（诊断不是 no_issue）**{pct(c['false_alarm'])}**；"
              f"诊断后最终答案仍正确 {pct(c['still_correct_after'])}", ""]
    n = s["natural"]
    lines += ["## 4. 真实失败（标签来自规则归因，标注证据尚未人工复核，仅作参考）", "",
              f"- n={n['n']}；与规则归因一致 {pct(n['agreement_with_rule'])}；诊断后最终答对 {pct(n['fixed'])}", "",
              "| 用例 | 规则归因 | 诊断主问题 | 拒答判断 | 最终结果 | 一致 |", "|---|---|---|---|---|---|"]
    for r in n["rows"]:
        mark = {True: "✓", False: "✗", None: "—"}[r["agrees_with_rule"]]
        lines.append(f"| {r['key']} | {r['rule_failure']} | {r['predicted']} | {r['abstention'] or '—'} | "
                     f"{r['final_outcome'] or '—'} | {mark} |")
    rel, cost = s["reliability"], s["cost"]
    tok = ("—" if cost["avg_input_tokens"] is None
           else f"{cost['avg_input_tokens']:.0f} / {cost['avg_output_tokens']:.0f}")
    p50 = "—" if cost["elapsed_p50_s"] is None else f"{cost['elapsed_p50_s']:.0f} s / {cost['elapsed_p95_s']:.0f} s"
    tools = "—" if cost["avg_tool_calls"] is None else f"{cost['avg_tool_calls']:.1f}"
    lines += ["", "## 5. 可靠性与成本", "",
              f"- 输出符合 Schema：{pct(rel['schema_valid'])}；引用与工具返回逐字一致：{pct(rel['quotes_verified'])}；"
              f"做了补充检索：{pct(rel['used_supplemental_search'])}；语料版本一致：{pct(rel['same_corpus_version'])}",
              f"- 疑似读取标签文件的诊断：{rel['leak_suspected']} 条（>0 时对应结果不可信）",
              f"- 单次诊断耗时 P50 / P95：{p50}；平均工具调用 {tools} 次；平均输入 / 输出 Token：{tok}",
              ""]
    return "\n".join(lines)


def report(args):
    bench, pairs = load_results(args.bench_dir, args.tag)
    s = summarize(pairs)
    stamp = args.bench_dir.name.removeprefix("diagnosis-bench-") + (f"-{args.tag}" if args.tag else "")
    out = PROJECT_DIR / "reports" / f"diagnosis-bench-{stamp}"
    out.with_suffix(".json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render(bench, s)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"报告：{out.with_suffix('.md')}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--answer-report", type=Path, required=True)
    b.add_argument("--config", default="hybrid:fast")
    b.add_argument("--dataset", type=Path, default=PROJECT_DIR / "retrieval_eval_v2.json")
    b.add_argument("--n-control", type=int, default=15)
    b.add_argument("--n-miss", type=int, default=20)
    b.add_argument("--n-loss", type=int, default=15)
    b.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run")
    r.add_argument("bench_dir", type=Path)
    r.add_argument("--dataset", type=Path, default=PROJECT_DIR / "retrieval_eval_v2.json")
    r.add_argument("--limit", type=int, help="只诊断前 N 条，用于试跑")
    r.add_argument("--agent-timeout", type=float, default=240.0)
    r.add_argument("--tag", help="结果写入 runs-<tag>/，用于同一批用例的多轮对比")
    r.add_argument("--no-repair", dest="repair", action="store_false", help="关闭同线程格式修正")
    s = sub.add_parser("report")
    s.add_argument("bench_dir", type=Path)
    s.add_argument("--tag")
    args = p.parse_args()
    {"build": build, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
