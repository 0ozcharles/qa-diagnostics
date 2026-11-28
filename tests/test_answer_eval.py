import json

import httpx
import pytest

from evaluate_answers import (
    attribute_failure,
    citation_metrics,
    cohen_kappa,
    evaluate_case,
    parse_judgement,
    retrieval_complete,
    summarize,
)

CASE = {"case_id": "M01", "question": "q", "evidence_groups": [["a", "a2"], ["b"]], "answerable": True}
UNANSWERABLE = {"case_id": "U01", "question": "q", "evidence_groups": [], "answerable": False}


def report(sources, citations=(), status="answered", run_status="ok"):
    return {
        "run_id": "r1",
        "status": run_status,
        "sources": {f"S{i}": {"chunk_id": cid} for i, cid in enumerate(sources, 1)},
        "answer": {
            "status": status,
            "answer": "回答",
            "citations": [{"source_id": s, "quote": "x"} for s in citations],
        },
        "usage": {"total": {"prompt_tokens": 100, "completion_tokens": 20}},
    }


def test_retrieval_complete_requires_every_group():
    assert retrieval_complete(CASE, report(["a2", "b"])) is True
    assert retrieval_complete(CASE, report(["a", "x"])) is False
    assert retrieval_complete(UNANSWERABLE, report(["a"])) is None


def test_citation_precision_and_group_recall():
    m = citation_metrics(CASE, report(["a", "x", "b"], citations=["S1", "S2", "S1"]))
    assert m["cited_chunk_ids"] == ["a", "x"]
    assert m["citation_precision"] == 0.5
    assert m["citation_group_recall"] == 0.5


def test_citation_metrics_without_citations():
    m = citation_metrics(CASE, report(["a"], status="insufficient_evidence"))
    assert m["citation_precision"] is None
    assert m["citation_group_recall"] == 0


def test_parse_judgement_validates_schema():
    ok = {"verdict": "correct", "missing_points": [], "unsupported_claims": [], "reason": "r"}
    assert parse_judgement(json.dumps(ok))["verdict"] == "correct"
    with pytest.raises(ValueError):
        parse_judgement(json.dumps({**ok, "verdict": "maybe"}))
    with pytest.raises(ValueError):
        parse_judgement(json.dumps({**ok, "extra": 1}))


@pytest.mark.parametrize("answerable,outcome,retrieved,expected", [
    (True, "correct", True, None),
    (True, "incorrect", False, "retrieval_miss"),
    (True, "false_refusal", False, "retrieval_miss"),
    (True, "false_refusal", True, "over_abstention"),
    (True, "partially_correct", True, "generation_error"),
    (False, "answered_unanswerable", None, "hallucination"),
    (False, "correct_refusal", None, None),
    (True, "pipeline_error", None, "pipeline_error"),
])
def test_attribute_failure(answerable, outcome, retrieved, expected):
    assert attribute_failure(answerable, outcome, retrieved) == expected


def test_cohen_kappa():
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert cohen_kappa([], []) is None


class FakeApp:
    def __init__(self, rep):
        self.rep = rep

    def ask(self, question, top_k, retrieval_mode):
        return self.rep


class FakeJudgeClient(httpx.Client):
    """真实的 httpx.Client + MockTransport，走和线上相同的 post_json 路径。"""

    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = 0
        super().__init__(base_url="https://judge.test", transport=httpx.MockTransport(self._handle))

    def _handle(self, request):
        self.calls += 1
        content = {"verdict": self.verdict, "missing_points": [], "unsupported_claims": [], "reason": "r"}
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
            "usage": {"total_tokens": 1},
        })


CHUNKS = {cid: {"section": cid, "text": cid} for cid in ("a", "a2", "b", "x")}


def test_evaluate_case_judged_generation_error():
    judge = FakeJudgeClient("partially_correct")
    row = evaluate_case(FakeApp(report(["a", "b"], ["S1"])), judge, "m", CASE, CHUNKS, "fast")
    assert judge.calls == 1
    assert row["outcome"] == "partially_correct"
    assert row["failure"] == "generation_error"


def test_evaluate_case_refusal_skips_judge():
    judge = FakeJudgeClient("correct")
    row = evaluate_case(FakeApp(report(["x"], status="insufficient_evidence")), judge, "m", CASE, CHUNKS, "fast")
    assert judge.calls == 0
    assert (row["outcome"], row["failure"]) == ("false_refusal", "retrieval_miss")


def test_evaluate_case_unanswerable_hallucination():
    row = evaluate_case(FakeApp(report(["x"], ["S1"])), FakeJudgeClient("correct"), "m", UNANSWERABLE, CHUNKS, "fast")
    assert (row["outcome"], row["failure"]) == ("answered_unanswerable", "hallucination")


def test_evaluate_case_pipeline_error():
    rep = report(["a"], run_status="error")
    rep["answer"] = None
    row = evaluate_case(FakeApp(rep), FakeJudgeClient("correct"), "m", CASE, CHUNKS, "fast")
    assert row["failure"] == "pipeline_error"


def test_summarize_rates_and_cost():
    judge = FakeJudgeClient("correct")
    rows = [
        evaluate_case(FakeApp(report(["a", "b"], ["S1", "S2"])), judge, "m", CASE, CHUNKS, "fast"),
        evaluate_case(FakeApp(report(["x"], status="insufficient_evidence")), judge, "m", CASE, CHUNKS, "fast"),
        evaluate_case(FakeApp(report(["x"], status="insufficient_evidence")), judge, "m", UNANSWERABLE, CHUNKS, "fast"),
    ]
    s = summarize(rows, price_in=2.0, price_out=8.0)
    assert s["answer_accuracy"] == 0.5
    assert s["false_refusal_rate"] == 0.5
    assert s["correct_refusal_rate"] == 1.0
    assert s["citation_precision"] == 1.0
    assert s["avg_cost_per_question"] == pytest.approx((300 * 2 + 60 * 8) / 1e6 / 3)
    assert s["failure_attribution"] == {"retrieval_miss": 1}


def test_transient_failures_are_retried_on_resume():
    from evaluate_answers import is_transient_failure
    assert is_transient_failure({"status": "error", "error": "DeadlineExceeded: 2 次尝试均超时"})
    assert is_transient_failure({"status": "error", "error": "ReadTimeout: timed out"})
    assert is_transient_failure({"status": "ok", "outcome": "judge_error"})
    # 模型输出不合规是真实失败，保留
    assert not is_transient_failure({"status": "error", "error": "ValueError: 引用不是原文连续片段"})
    assert not is_transient_failure({"status": "ok", "outcome": "correct"})
