import random

import pytest

from build_eval_zh import (
    SEED,
    SPOTCHECK_SEED,
    apply_review,
    assign_splits,
    build_groups,
    eligible,
    is_duplicate,
    lexical_overlap,
    longest_common_run,
    outcome_of,
    parse_fix,
    pick_pairs,
    pick_spotcheck,
    screen_question,
    spotcheck_stats,
    stratified_sample,
)

ART = "第三十九条 劳动者有下列情形之一的，用人单位可以解除劳动合同：（一）在试用期间被证明不符合录用条件的；"


def test_eligible_filters_boilerplate_and_short():
    assert eligible({"kind": "article", "text": ART})
    assert not eligible({"kind": "article", "text": "第九十八条 本法自2008年1月1日起施行。" + "。" * 40})
    assert not eligible({"kind": "article", "text": "第一条 为了完善劳动合同制度，保护劳动者的合法权益，制定本法。" + "。" * 20})
    assert not eligible({"kind": "preamble", "text": ART})
    assert not eligible({"kind": "article", "text": "第二条 很短。"})


def test_stratified_sample_covers_docs_and_is_reproducible():
    doc_of = {f"{d}{i}": d for d in "ABC" for i in range({"A": 20, "B": 5, "C": 1}[d])}
    pool = sorted(doc_of)
    picked = stratified_sample(pool, doc_of, 10, random.Random(1))
    assert len(picked) == 10 and len(set(picked)) == 10
    assert {doc_of[p] for p in picked} == {"A", "B", "C"}
    assert sum(doc_of[p] == "A" for p in picked) > sum(doc_of[p] == "B" for p in picked)
    assert stratified_sample(pool, doc_of, 10, random.Random(1)) == picked


def test_pick_pairs_skips_near_duplicates_and_same_chapter():
    chunks = {
        "a": {"document_id": "d1", "section": "法 / 第一章 / 第一条", "kind": "article", "text": ART},
        "b": {"document_id": "d1", "section": "法 / 第一章 / 第二条", "kind": "article", "text": ART},
        "c": {"document_id": "d2", "section": "法二 / 第三章 / 第五条", "kind": "article", "text": ART},
        "d": {"document_id": "d3", "section": "法三 / 第一章 / 第九条", "kind": "article", "text": ART},
    }
    neighbors = {"a": [("b", 0.8), ("c", 0.95), ("d", 0.8)]}
    pairs = pick_pairs(["a"], neighbors, chunks, 5, set())
    assert pairs == [("a", "d")]  # b 同一章，c 相似度过高


def test_overlap_and_copy_detection():
    assert lexical_overlap("用人单位可以解除劳动合同吗", [ART]) > 0.8
    assert lexical_overlap("老板能直接把我开了吗", [ART]) < 0.2
    assert longest_common_run("试用期间被证明不符合录用条件怎么办", ART) >= 12


def test_screen_question():
    assert screen_question("短", [ART], "single_fact")[0] == "length"
    assert screen_question("本条规定用人单位在什么情况下可以解除合同？", [ART], "single_fact")[0] == "referential"
    # 整句照搬（≥20 字）丢弃；12～19 字多是机构名、法律名或固定说法，只标记给人工复核
    assert screen_question("劳动者有下列情形之一的，用人单位可以解除劳动合同，具体指哪些？", [ART], "single_fact")[0] == "copies_text"
    assert screen_question("劳动者在试用期间被证明不符合录用条件的，公司能怎么做？", [ART], "single_fact") == (None, ["partial_copy"])
    reason, flags = screen_question("我刚入职两个月，公司说我不符合招聘时的要求要辞退我，合法吗？", [ART], "paraphrase")
    assert reason is None and flags == []
    # 口语化题更严：8 字标记，12 字丢弃
    assert screen_question("我还在试用期间被证明不符合，老板能开我吗？", [ART], "paraphrase") == (None, ["partial_copy"])
    assert screen_question("我在试用期间被证明不符合录用条件，老板能开我吗？", [ART], "paraphrase")[0] == "copies_text"
    assert screen_question("某市2026年最低工资标准是多少？", [], "unanswerable") == (None, [])


def test_is_duplicate():
    assert is_duplicate("试用期最长可以约定多久？", ["试用期最长能约定多久？"])
    assert not is_duplicate("年休假有几天？", ["试用期最长能约定多久？"])


def test_assign_splits_stratified():
    cases = [{"case_id": f"{c}{i}", "category": c} for c in "XY" for i in range(10)]
    assign_splits(cases, random.Random(0), 0.6)
    for cat in "XY":
        assert sum(c["split"] == "test" for c in cases if c["category"] == cat) == 6


def case():
    return {
        "case_id": "M01", "category": "multi_intent", "question": "q", "answerable": True,
        "seed_chunk_ids": ["a", "b"], "equivalent_candidates": {"A1": "a1", "A2": "a2", "B1": "b1"},
        "equivalents": ["A1"], "review_status": "draft_llm",
    }


def test_build_groups():
    assert build_groups(case()) == [["a", "a1"], ["b"]]


def test_parse_fix():
    assert parse_fix("+A2 -A1") == ({"A2"}, {"A1"})
    assert parse_fix("") == (set(), set())
    with pytest.raises(ValueError):
        parse_fix("A2")


def test_apply_review():
    c = case()
    u = {"case_id": "U01", "category": "unanswerable", "question": "u", "answerable": False,
         "evidence_groups": [], "review_status": "draft_llm"}
    pending = {**case(), "case_id": "M02"}
    dataset = {"cases": [c, u, pending]}
    rows = [
        {"case_id": "M01", "decision": "edit", "edited_question": "新问题", "fix_equivalents": "+B1 -A1"},
        {"case_id": "U01", "decision": "drop"},
        {"case_id": "M02", "decision": ""},
    ]
    updated, stats = apply_review(dataset, rows)
    assert stats == {"reviewed": 2, "edited": 1, "equivalents_fixed": 1, "dropped": 1, "unreviewed": 1}
    m01 = updated["cases"][0]
    assert m01["question"] == "新问题" and m01["review_status"] == "human_verified"
    assert m01["evidence_groups"] == [["a"], ["b", "b1"]]
    assert [x["case_id"] for x in updated["cases"]] == ["M01", "M02"]
    with pytest.raises(ValueError):
        apply_review(dataset, [{"case_id": "M01", "decision": "maybe"}])
    with pytest.raises(ValueError):
        apply_review(dataset, [{"case_id": "M01", "decision": "keep", "fix_equivalents": "+C9"}])
    # 分两次复核：第二张表里没填的已复核题不算"未复核"
    _, again = apply_review(updated, [])
    assert again == {"previously_verified": 1, "unreviewed": 1}


def test_pick_spotcheck():
    cases = [{"case_id": f"{c}{i:02d}", "category": c, "auto_flags": []} for c in "FPU" for i in range(20)]
    cases[40]["auto_flags"] = ["likely_answerable"]  # U00
    targeted, sampled = pick_spotcheck(cases, 12, random.Random(0), include=["U05"])
    assert targeted == ["U00", "U05"]
    assert len(sampled) == 12 and not set(sampled) & set(targeted)
    assert {s[0] for s in sampled} == {"F", "P", "U"}
    assert pick_spotcheck(cases, 12, random.Random(0), include=["U05"]) == (targeted, sampled)
    with pytest.raises(ValueError):
        pick_spotcheck(cases, 12, random.Random(0), include=["X99"])
    # 抽检与划分 dev/test 共用种子时，两边洗牌顺序相同，样本会几乎全部落在 test
    assert SPOTCHECK_SEED != SEED


def test_spotcheck_stats():
    rows = [
        {"case_id": "a", "decision": "keep"},
        {"case_id": "b", "decision": "keep", "fix_equivalents": "+A1"},  # 只改等价条文也算修改
        {"case_id": "c", "decision": "drop"},
        {"case_id": "d", "decision": ""},
        {"case_id": "z", "decision": "keep"},  # 不在样本里
    ]
    assert outcome_of(rows[1]) == "edit" and outcome_of(rows[3]) is None
    stats = spotcheck_stats(rows, ["a", "b", "c", "d"])
    assert stats == {"reviewed": 3, "sampled": 4, "keep": 1, "edit": 1, "drop": 1,
                     "accuracy": 0.333, "usable_after_edit": 0.667}
