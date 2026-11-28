import pytest

from rag_answer import check_citations, normalize_for_quote

SOURCES = {
    "S1": {"text": "Use the [Merging of parameters](../x.md) rules, or call `.build_request()`.\n\n"
                   "```pycon\n>>> with httpx.Client() as client:\n...     r = client.get(url)\n```"},
    "S2": {"text": "Timeouts default to 5 seconds."},
}


def ok(quote, sid="S1", answer="见文档 [S1]"):
    return {"status": "answered", "answer": answer, "citations": [{"source_id": sid, "quote": quote}]}


def test_normalize_strips_markdown_links_backticks_and_whitespace():
    assert normalize_for_quote("a [b c](http://x)  `d`\n**e**") == "a b c d e"


def test_quote_with_link_syntax_removed_passes():
    check_citations(ok("Use the Merging of parameters rules, or call .build_request()."), SOURCES)


def test_quote_with_reflowed_whitespace_passes():
    check_citations(ok("... r = client.get(url)"), SOURCES)


def test_changed_code_prompt_still_fails():
    with pytest.raises(ValueError, match="连续原文"):
        check_citations(ok(">>>     r = client.get(url)"), SOURCES)


def test_paraphrase_still_fails():
    with pytest.raises(ValueError, match="连续原文"):
        check_citations(ok("Timeouts default to five seconds.", "S2", "见 [S2]"), SOURCES)


def test_missing_citations_field_fails():
    with pytest.raises(ValueError, match="数组"):
        check_citations({"status": "answered", "answer": "见 [S1]"}, SOURCES)


def test_marker_mismatch_fails():
    with pytest.raises(ValueError, match="不一致"):
        check_citations(ok("Timeouts default to 5 seconds.", "S2", "见 [S1]"), SOURCES)
