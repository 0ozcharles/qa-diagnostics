import pytest

import corpus_config
from ingest_laws import check_numbering, cn_to_int, split_articles

LAW = """# 中华人民共和国示例法

2007年6月29日 第十届全国人民代表大会常务委员会第二十八次会议通过

<!-- INFO END -->

## 第一章 总则

第一条 为了示例，制定本法。

第二条 用人单位应当遵守本法。

国家机关参照执行。

## 第二章 合同

### 第一节 订立

第三条 订立合同，应当遵循平等自愿原则。

第四条　全角空格分隔的条文。
本条第二行。

第五条 本法自公布之日起施行。

示例税率表一（综合所得适用）

（注：本表仅为示例。）
"""


def test_cn_to_int():
    cases = {"一": 1, "十": 10, "十一": 11, "二十": 20, "三十九": 39, "一百": 100, "一百零五": 105, "九十八": 98}
    assert {k: cn_to_int(k) for k in cases} == cases
    with pytest.raises(ValueError):
        cn_to_int("第")


def test_split_articles_structure():
    chunks = split_articles(LAW, "fallback")
    kinds = [c["kind"] for c in chunks]
    assert kinds == ["preamble", "article", "article", "article", "article", "article", "appendix"]
    pre, a1, a2, a3, a4, a5, table = chunks
    assert pre["section"] == "中华人民共和国示例法 / 制定与修改" and "2007年6月29日" in pre["text"]
    assert a1["section"] == "中华人民共和国示例法 / 第一章 总则 / 第一条"
    # 多款条文整条保留
    assert "国家机关参照执行" in a2["text"] and a2["article_no"] == 2
    assert a3["section"] == "中华人民共和国示例法 / 第二章 合同 / 第一节 订立 / 第三条"
    assert a4["article"] == "第四条" and "本条第二行" in a4["text"]
    # 附表单独成片段，不并入最后一条
    assert "税率表" not in a5["text"] and table["section"].endswith("示例税率表一（综合所得适用）")
    assert "本表仅为示例" in table["text"]


def test_split_line_numbers_match_text():
    lines = LAW.splitlines()
    for c in split_articles(LAW, "x"):
        original = "\n".join(lines[c["start_line"] - 1:c["end_line"]])
        assert original.strip() == c["text"].strip()


def test_check_numbering():
    chunks = split_articles(LAW, "x")
    assert check_numbering(chunks, "d") == []
    broken = [c for c in chunks if c["article_no"] != 3]
    assert check_numbering(broken, "d") == ["d：第 2 条之后是第 4 条"]


def test_resolve_corpus_dir(tmp_path):
    (tmp_path / "httpx-0.28.1-abc-sections-v1").mkdir()
    (tmp_path / "cnlaw-labor-x-y-articles-v1").mkdir()
    assert corpus_config.resolve_corpus_dir("cnlaw", tmp_path).name == "cnlaw-labor-x-y-articles-v1"
    assert corpus_config.resolve_corpus_dir("httpx-0.28.1-abc-sections-v1", tmp_path).name.startswith("httpx")
    with pytest.raises(SystemExit):
        corpus_config.resolve_corpus_dir("nothing", tmp_path)


def test_default_corpus_and_prompts_unchanged():
    """不设 RAG_CORPUS 时仍是 httpx，提示词逐字不变（已有实验数字依然有效）。"""
    from evaluate_answers import JUDGE_PROMPT
    from query_planner import PLANNER_PROMPT
    from rag_answer import SYSTEM_PROMPT

    assert corpus_config.CORPUS_DIR.name == corpus_config.DEFAULT_SNAPSHOT
    assert corpus_config.report_prefix() == ""
    assert corpus_config.DEFAULT_RETRIEVAL_METHOD == "hybrid"
    for prompt in (SYSTEM_PROMPT, PLANNER_PROMPT, JUDGE_PROMPT):
        assert corpus_config.apply_domain(prompt) == prompt


def test_law_replacements_all_apply():
    """法规语料的每条替换都要命中某个提示词，防止提示词改动后替换悄悄失效。"""
    from evaluate_answers import JUDGE_PROMPT
    from query_planner import PLANNER_PROMPT
    from rag_answer import SYSTEM_PROMPT

    law = corpus_config.profile_for("cnlaw-labor-x")
    prompts = (SYSTEM_PROMPT, PLANNER_PROMPT, JUDGE_PROMPT)
    for old, _ in law["prompt_replacements"]:
        assert any(old in p for p in prompts), old
    replaced = [corpus_config.apply_domain(p, law) for p in prompts]
    assert all("技术" not in p and "API" not in p for p in replaced)
    assert replaced[0].startswith("你是劳动社保法律法规问答助手")


def test_law_corpus_defaults_to_dense():
    """法规语料上 dev 的纯向量检索优于所有混合检索参数组合，默认改用 dense。"""
    from hybrid_retrieval import METHODS

    law = corpus_config.profile_for("cnlaw-labor-x")
    assert law["default_retrieval_method"] == "dense"
    assert all(p["default_retrieval_method"] in METHODS for p in corpus_config.PROFILES)
