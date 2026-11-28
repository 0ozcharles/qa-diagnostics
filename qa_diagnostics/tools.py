import json

# 模拟的一条失败问答记录
FAILURE_CASES = {
    "CASE-001": {
        "question": "出差结束后，多少天内需要提交报销？",
        "original_answer": "需要在 60 天内提交。",
        "retrieved_documents": [
            {
                "document_id": "travel-policy-001",
                "text": "所有差旅报销须在出差结束后 30 天内提交。",
            }
        ],
    }
}
FAILURE_CASES.update({
    "CASE-002": {
        "question": "出差结束后，多少天内需要提交报销？",
        "original_answer": "需要在 30 天内提交。",
        "retrieved_documents": [
            {
                "document_id": "travel-policy-001",
                "text": "所有差旅报销须在出差结束后 30 天内提交。",
            }
        ],
    },
    "CASE-003": {
        "question": "出差结束后，多少天内需要提交报销？",
        "original_answer": "需要在 30 天内提交。",
        "retrieved_documents": [
            {
                "document_id": "travel-materials-001",
                "text": "申请差旅报销时，应提供发票及行程单。",
            }
        ],
    },
})
FAILURE_CASES.update({
    "CASE-005": {
        "question": "出差结束后，多少天内需要提交报销？",
        "original_answer": "需要在出差结束后 90 天内提交。",
        "retrieved_documents": [
            {
                "document_id": "travel-policy-001",
                "text": "所有差旅报销须在出差结束后 30 天内提交。",
            },
            {
                "document_id": "travel-archive-001",
                "text": "报销材料须在审核完成后 90 天内归档。",
            },
        ],
    },
})
FAILURE_CASES.update({
    "CASE-006": {
        "question": "出差单 TRIP-006 对应的出差结束后，多少天内需要提交报销？",
        "original_answer": "需要在出差结束后 45 天内提交。",
        "retrieved_documents": [
            {
                "document_id": "trip-record-006",
                "text": "出差单 TRIP-006 的差旅类别为 B 类。",
            },
            {
                "document_id": "travel-category-policy-001",
                "text": (
                    "A 类差旅报销须在出差结束后 30 天内提交。"
                    "B 类差旅报销须在出差结束后 45 天内提交。"
                ),
            },
        ],
    },
})

def get_failure_case(case_id: str) -> dict:
    """根据编号查询失败问答记录，返回问题、历史回答和检索证据。"""
    case = FAILURE_CASES.get(case_id)

    if case is None:
        return {"status": "not_found", "case_id": case_id}

    return {"status": "ok", "case_id": case_id, **case}


if __name__ == "__main__":
    result = get_failure_case("CASE-001")
    print(json.dumps(result, ensure_ascii=False, indent=2))