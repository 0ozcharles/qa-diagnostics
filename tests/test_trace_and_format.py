import json

from diagnose_run import extract_json_object
from diagnosis_benchmark import format_stats
from trace_view import compact_trace

OBJ = {"run_id": "x", "primary_issue": "no_issue"}


def test_extract_plain_json_untouched():
    text = json.dumps(OBJ)
    assert extract_json_object(text) == (text, False)


def test_extract_strips_code_fence_and_prose():
    body = json.dumps(OBJ, ensure_ascii=False)
    for raw in (f"```json\n{body}\n```", f"关键证据是 {{这里不是 JSON}}。\n{body}\n以上。"):
        text, extracted = extract_json_object(raw)
        assert extracted and json.loads(text) == OBJ


def test_extract_gives_up_without_object():
    assert extract_json_object("完全没有 JSON") == ("完全没有 JSON", False)


def report(dropped=False, altered=False):
    results = [
        {"rank": 1, "chunk_id": "a", "section": "A", "text": "alpha", "signals": {}},
        {"rank": 2, "chunk_id": "b", "section": "B", "text": "beta", "signals": {}},
    ]
    prompt_sources = results[:1] if dropped else results
    sources = {f"S{i}": r for i, r in enumerate(prompt_sources, 1)}
    user = {"question": "q", "sources": [
        {"source_id": sid, "section": r["section"], "text": r["text"] + ("!" if altered else "")}
        for sid, r in sources.items()]}
    return {
        "run_id": "r", "query": "q", "status": "ok", "retrieval_mode": "fast",
        "retrieval": {"status": "ok", "index_metadata": {"snapshot_id": "s"}, "results": results,
                      "original": {"results": results}},
        "sources": {sid: {**r, "source_url": "u"} for sid, r in sources.items()},
        "request": {"model": "m", "temperature": 0, "messages": [
            {"role": "system", "content": "rules"}, {"role": "user", "content": json.dumps(user)}]},
        "api_response": {"choices": [{"finish_reason": "stop", "message": {"content": "{...}"}}],
                         "usage": {"total_tokens": 9}},
        "answer": {"status": "answered", "answer": "x [S1]", "citations": []},
    }


def test_compact_trace_keeps_each_text_once():
    t = compact_trace(report())
    dumped = json.dumps(t)
    assert dumped.count("alpha") == 1 and dumped.count("beta") == 1
    assert [s["chunk_id"] for s in t["model_input"]["sources"]] == ["a", "b"]
    assert all("text" not in s for s in t["model_input"]["sources"])
    assert t["api_response"] == {"finish_reason": "stop", "usage": {"total_tokens": 9}}
    assert t["model_input"]["system_prompt"] == "rules"
    assert "original" not in t["retrieval"]


def test_compact_trace_shows_context_loss_and_altered_input():
    t = compact_trace(report(dropped=True))
    assert {r["chunk_id"] for r in t["retrieval"]["results"]} == {"a", "b"}
    assert [s["chunk_id"] for s in t["model_input"]["sources"]] == ["a"]
    altered = compact_trace(report(altered=True))
    assert all(s["text"].endswith("!") for s in altered["model_input"]["sources"])


def test_format_stats():
    ok = {"status": "ok", "format": {"strict_valid": True, "extracted": False, "first_error": None, "repaired": False}}
    fenced = {"status": "ok", "format": {"strict_valid": False, "extracted": True, "first_error": None, "repaired": False}}
    fixed = {"status": "ok", "format": {"strict_valid": False, "extracted": False, "first_error": "E",
                                        "repaired": True, "repair_valid": True}}
    loop = {"status": "loop_limit"}
    s = format_stats([ok, fenced, fixed, loop])
    assert s["strict_valid"] == 0.25 and s["valid_after_extraction"] == 0.5 and s["valid_final"] == 0.75
    assert (s["repair_attempts"], s["repair_success"]) == (1, 1)
    assert format_stats([loop]) is None
