"""语料选择与按语料的配置（无第三方依赖，各脚本都可以导入）。

用环境变量 RAG_CORPUS 切换语料：
- 不设置：默认 httpx 英文文档（原有实验全部基于它，行为与之前完全一致）；
- 设为 data/corpora 下的完整目录名；
- 或设为别名前缀，例如 RAG_CORPUS=cnlaw，匹配唯一一个以 "cnlaw-" 开头的目录。

每个语料有一份配置：评测集、默认检索方法、混合检索参数、报告文件名前缀，以及提示词里的领域用语替换。
httpx 的替换表为空，提示词逐字不变。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CORPORA_DIR = PROJECT_DIR / "data" / "corpora"
DEFAULT_SNAPSHOT = "httpx-0.28.1-a85542731e95-sections-v1"

# 按快照目录名前缀匹配；先匹配到的生效。
PROFILES = [
    {
        "prefix": "httpx-",
        "tag": "",
        "dataset": "retrieval_eval_v2.json",
        "default_retrieval_method": "hybrid",
        # 只在 dev 上调出（tune_hybrid.py），与 ablation.py 的 TUNED 一致。
        "hybrid_params": {"bm25_max_df_ratio": 0.1, "bm25_weight": 0.3},
        "prompt_replacements": [],
    },
    {
        "prefix": "cnlaw-",
        "tag": "cnlaw",
        "dataset": "retrieval_eval_zh.json",
        # dev 上纯向量检索 Recall@5 99.2%，网格搜索的 15 组混合检索参数最好只有 96.8%
        # （reports/cnlaw-tune-dev-*.md），所以默认用纯向量检索；test 结果一致。
        "default_retrieval_method": "dense",
        # dev 网格搜索的最优组合，恰好与 httpx 相同；只在显式选择 hybrid 时使用。
        "hybrid_params": {"bm25_max_df_ratio": 0.1, "bm25_weight": 0.3},
        "prompt_replacements": [
            ("研发技术文档", "劳动社保法律法规"),
            ("技术文档", "劳动社保法律法规"),
            ("参数名、默认值、异常名、写法", "适用条件、期限、比例、金额、责任主体"),
            ("同一知识点的参数名、使用方法、代码示例", "同一知识点的适用条件、具体规定、例外情形"),
            ("保留必要的技术背景", "保留必要的背景"),
            ("保留原问题中的 API 名称、数字和限制条件", "保留原问题中的法律名称、条文序号、数字和限制条件"),
            ("保留原有技术标识", "保留原有的法律名称与条文序号"),
            ("不要编造参数、文档内容或来源编号", "不要编造条文、文档内容或来源编号"),
            ("根据文档，可以这样配置……[S1]", "根据规定，……[S1]"),
        ],
    },
]


def resolve_corpus_dir(value: str | None = None, corpora_dir: Path = CORPORA_DIR) -> Path:
    value = (value if value is not None else os.environ.get("RAG_CORPUS", "")).strip() or DEFAULT_SNAPSHOT
    exact = corpora_dir / value
    if exact.is_dir():
        return exact
    matches = sorted(p for p in corpora_dir.glob(f"{value}-*") if p.is_dir())
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"RAG_CORPUS={value!r}：data/corpora 下没有对应语料，请先运行采集脚本。")
    names = "、".join(p.name for p in matches)
    raise SystemExit(f"RAG_CORPUS={value!r} 匹配到多个语料：{names}，请写完整目录名。")


def profile_for(snapshot_id: str) -> dict:
    for item in PROFILES:
        if snapshot_id.startswith(item["prefix"]):
            return item
    raise SystemExit(f"语料 {snapshot_id} 没有配置，请在 corpus_config.PROFILES 中添加。")


CORPUS_DIR = resolve_corpus_dir()
PROFILE = profile_for(CORPUS_DIR.name)
HYBRID_PARAMS = dict(PROFILE["hybrid_params"])
DEFAULT_RETRIEVAL_METHOD = PROFILE["default_retrieval_method"]


def default_dataset() -> Path:
    return PROJECT_DIR / PROFILE["dataset"]


def report_prefix() -> str:
    """报告文件名前缀：默认语料为空，保持原有文件名格式。"""
    return f"{PROFILE['tag']}-" if PROFILE["tag"] else ""


def apply_domain(prompt: str, profile: dict | None = None) -> str:
    for old, new in (profile or PROFILE)["prompt_replacements"]:
        prompt = prompt.replace(old, new)
    return prompt


def check_dataset_matches(dataset: dict) -> None:
    """评测集必须对应当前语料，防止忘设 RAG_CORPUS 时用错索引。"""
    expected = dataset.get("snapshot_id")
    if expected and expected != CORPUS_DIR.name:
        raise SystemExit(
            f"评测集对应语料 {expected}，当前语料是 {CORPUS_DIR.name}。"
            f"请设置 RAG_CORPUS={expected} 后再运行。"
        )
