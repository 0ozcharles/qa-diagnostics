"""检索评测指标。

证据用 evidence_groups 表示：一道题可能需要多块证据（多意图题），
每个组内的片段互为替代，命中组内任意一个即视为该组被找到。
"""

from __future__ import annotations

import math
from typing import Sequence


def score_ranking(retrieved_ids: Sequence[str], evidence_groups: Sequence[Sequence[str]], k: int = 5) -> dict:
    groups = [set(group) for group in evidence_groups]
    if not groups:
        raise ValueError("没有证据组的题目不参与检索指标计算")

    top = list(retrieved_ids[:k])
    relevant = set().union(*groups)

    first_rank = next(
        (rank for rank, cid in enumerate(top, start=1) if cid in relevant),
        None,
    )
    covered = [bool(group & set(top)) for group in groups]

    # nDCG：某位置首次覆盖一个新证据组时记 1 分，重复覆盖同一组不再加分。
    seen_groups: set[int] = set()
    dcg = 0.0
    for position, cid in enumerate(top, start=1):
        new = {
            g for g, group in enumerate(groups)
            if cid in group and g not in seen_groups
        }
        if new:
            seen_groups |= new
            dcg += 1.0 / math.log2(position + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(groups), k) + 1))

    return {
        "hit_at_1": bool(top and top[0] in relevant),
        f"hit_at_{k}": first_rank is not None,
        f"recall_at_{k}": sum(covered) / len(groups),
        f"complete_at_{k}": all(covered),
        f"mrr_at_{k}": 1.0 / first_rank if first_rank else 0.0,
        f"ndcg_at_{k}": dcg / ideal if ideal else 0.0,
        "first_relevant_rank": first_rank,
        "missing_groups": [i for i, hit in enumerate(covered) if not hit],
    }


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值分位数，q 取 0～100。"""
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def auroc(positive: Sequence[float], negative: Sequence[float]) -> float | None:
    """正样本得分高于负样本的概率（Mann–Whitney U），并列记 0.5。"""
    if not positive or not negative:
        return None
    wins = 0.0
    for p in positive:
        for n in negative:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positive) * len(negative))
