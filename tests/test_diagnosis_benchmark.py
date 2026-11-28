import random

from diagnosis_benchmark import (
    classification_metrics,
    final_outcome,
    injection_holds,
    interleave_by_category,
    leak_suspected,
    predicted_issue,
    summarize,
    target_recovered,
    tool_usage,
)


def test_interleave_covers_categories_round_robin():
    rows = [{"case_id": f"{c}{i}", "category": c} for c in "ABC" for i in range(3)]
    ordered = interleave_by_category(rows, random.Random(0))
    assert len(ordered) == 9
    assert [r["category"] for r in ordered[:3]] == ["A", "B", "C"]
    assert interleave_by_category(rows, random.Random(0)) == ordered  # 同种子可复现


def test_injection_holds():
    t = {"g1"}
    assert injection_holds("retrieval_miss", {"a", "b"}, {"a", "b"}, t)
    assert not injection_holds("retrieval_miss", {"a", "g1"}, {"a"}, t)
    assert injection_holds("context_loss", {"a", "g1"}, {"a"}, t)
    assert not injection_holds("context_loss", {"a", "g1"}, {"a", "g1"}, t)
    assert not injection_holds("context_loss", {"a"}, {"a"}, t)


def test_leak_detection_reads_tool_args_only():
    clean = {"messages": [{"tool_calls": [{"name": "get_run_trace", "args": {"run_id": "x"}}]}]}
    leaky = {"messages": [{"tool_calls": [{"name": "read_file", "args": {"path": "/p/experiments/diagnosis-bench-1/cases.json"}}]}]}
    assert not leak_suspected(clean)
    assert leak_suspected(leaky)


def test_tool_usage_counts_calls_and_tokens():
    state = {"messages": [
        {"type": "ai", "tool_calls": [{"name": "get_run_trace"}, {"name": "search_knowledge"}],
         "usage_metadata": {"input_tokens": 100, "output_tokens": 10}},
        {"type": "ai", "tool_calls": [{"name": "search_knowledge"}],
         "response_metadata": {"token_usage": {"prompt_tokens": 50, "completion_tokens": 5}}},
    ]}
    u = tool_usage(state)
    assert u["total_calls"] == 3 and u["calls"]["search_knowledge"] == 2
    assert u["tokens"] == {"input": 150, "output": 15, "reported": True}


def diag(evidence, answer="修正 [E1]"):
    return {"corrected_answer": answer, "evidence": evidence}


def test_target_recovered_requires_cited_verified_and_right_origin():
    ev = [{"ref": "E1", "origin": "supplemental", "chunk_id": "g1", "quote": "q"}]
    assert target_recovered(diag(ev), {"E1": True}, {"g1"}, "retrieval_miss")
    assert not target_recovered(diag(ev), {"E1": False}, {"g1"}, "retrieval_miss")  # 引用没核验通过
    assert not target_recovered(diag(ev, "修正，无引用"), {"E1": True}, {"g1"}, "retrieval_miss")  # 没在答案里用
    hist = [{"ref": "E1", "origin": "historical", "chunk_id": "g1", "quote": "q"}]
    assert not target_recovered(diag(hist), {"E1": True}, {"g1"}, "retrieval_miss")  # 历史检索里本不该有
    assert target_recovered(diag(hist), {"E1": True}, {"g1"}, "context_loss")


def test_final_outcome():
    assert final_outcome("answered", "false_refusal", "correct") == "correct"
    assert final_outcome("answered", "false_refusal", None) == "judge_error"
    assert final_outcome("unchanged", "correct", None) == "correct"
    assert final_outcome("insufficient_evidence", "correct", None) == "refused"


def test_classification_metrics():
    m = classification_metrics([
        ("retrieval_miss", "retrieval_miss"), ("retrieval_miss", "unknown"),
        ("context_loss", "retrieval_miss"), ("no_issue", "no_issue"),
    ])
    assert m["accuracy"] == 0.5
    assert m["per_class"]["retrieval_miss"]["recall"] == 0.5
    assert m["per_class"]["retrieval_miss"]["precision"] == 0.5
    assert m["per_class"]["context_loss"]["recall"] == 0.0
    assert m["confusion"]["retrieval_miss"] == {"retrieval_miss": 1, "unknown": 1}


def ok_result(issue, final="correct", recovered=True, abstention="not_applicable"):
    return {
        "status": "ok", "elapsed_seconds": 20.0, "leak_suspected": False,
        "tools": {"total_calls": 3, "tokens": {"input": 1000, "output": 100, "reported": True}},
        "diagnosis": {"primary_issue": issue, "original_abstention": abstention},
        "checks": {"quotes_match_tool_results": True, "same_corpus_version": True,
                   "supplemental_tool_result_available": True},
        "target_recovered": recovered, "final_outcome": final,
    }


def test_summarize_end_to_end_shapes():
    miss = {"kind": "injected", "case_id": "a", "key": "rm-a", "original_outcome": "false_refusal",
            "truth": {"primary_issue": "retrieval_miss", "target_chunk_ids": ["g"]}}
    ctrl = {"kind": "control", "case_id": "b", "key": "c-b", "original_outcome": "correct",
            "truth": {"primary_issue": "no_issue", "target_chunk_ids": []}}
    nat = {"kind": "natural", "case_id": "c", "key": "n-c", "original_outcome": "false_refusal",
           "truth": {"rule_failure": "over_abstention", "target_chunk_ids": ["g"]}}
    pending = {**ctrl, "key": "c-x"}
    s = summarize([
        (miss, ok_result("retrieval_miss")),
        (ctrl, ok_result("unsupported_claim", recovered=None)),
        (nat, ok_result("no_issue", abstention="unreasonable")),
        (pending, None),
        ({**miss, "key": "rm-z"}, {"status": "schema_error", "elapsed_seconds": 5.0, "leak_suspected": False,
                                   "tools": {"total_calls": 1, "tokens": {"input": 0, "output": 0, "reported": False}}}),
    ])
    assert (s["planned"], s["completed"]) == (5, 4)
    assert s["injected"]["retrieval_miss"]["correct_class"] == 0.5
    assert s["injected"]["retrieval_miss"]["before_correct"] == 0.0
    assert s["injected"]["retrieval_miss"]["after_correct"] == 0.5
    assert s["controls"]["false_alarm"] == 1.0
    assert s["natural"]["agreement_with_rule"] == 1.0
    assert s["reliability"]["schema_valid"] == 0.75
    assert predicted_issue({"status": "schema_error"}) == "invalid"


def test_loop_limit_counts_as_failure_not_pending(tmp_path):
    import json
    from diagnosis_benchmark import is_loop_limit, load_results
    case = {"kind": "control", "case_id": "a", "key": "control-a", "original_outcome": "correct",
            "truth": {"primary_issue": "no_issue", "target_chunk_ids": []}}
    (tmp_path / "cases.json").write_text(json.dumps({"cases": [case]}))
    folder = tmp_path / "runs" / "control-a"
    folder.mkdir(parents=True)
    runtime = json.dumps({"status": "error", "error": "Recursion limit of 100 reached ... GRAPH_RECURSION_LIMIT"})
    (folder / "runtime_response.txt").write_text(runtime)
    assert is_loop_limit(runtime) and not is_loop_limit("ReadTimeout")
    _, pairs = load_results(tmp_path)
    s = summarize(pairs)
    assert s["completed"] == 1 and s["status_counts"] == {"loop_limit": 1}
    assert s["controls"]["false_alarm"] == 1.0          # 没给出 no_issue，算误报 / 失败
    assert s["classification_valid_only"]["n"] == 0
