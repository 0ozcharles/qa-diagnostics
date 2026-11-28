from uuid import UUID

import httpx


SERVICE_URL = "http://127.0.0.1:8002"


async def call_service(method: str, path: str, **kwargs):
    """请求本地知识库服务，并区分服务故障与记录不存在。"""
    try:
        async with httpx.AsyncClient(
            base_url=SERVICE_URL,
            timeout=httpx.Timeout(30.0, connect=3.0),
            trust_env=False,
        ) as client:
            response = await client.request(method, path, **kwargs)

    except httpx.TimeoutException:
        return {
            "status": "error",
            "code": "service_timeout",
            "message": "知识库服务响应超时，无法据此判断记录是否存在。",
        }

    except httpx.RequestError:
        return {
            "status": "error",
            "code": "service_unavailable",
            "message": "无法连接知识库服务，请确认 rag_api.py 正在运行。",
        }

    try:
        data = response.json()
    except ValueError:
        return {
            "status": "error",
            "code": "invalid_response",
            "message": "知识库服务返回了无法解析的 JSON。",
        }

    if not isinstance(data, dict):
        return {
            "status": "error",
            "code": "invalid_response",
            "message": "知识库服务返回的数据格式不符合预期。",
        }

    if response.is_success:
        return data

    detail = data.get("detail")

    # 只有接口明确说明记录不存在，才返回 not_found。
    # 服务地址错误等其他 404，不能冒充记录不存在。
    if (
        response.status_code == 404
        and isinstance(detail, dict)
        and detail.get("code") == "run_not_found"
    ):
        return {
            "status": "not_found",
            "run_id": detail.get("run_id"),
            "message": detail.get("message"),
        }

    return {
        "status": "error",
        "code": f"http_{response.status_code}",
        "detail": detail,
    }


async def get_run_trace(arguments, context):
    """读取一次真实问答的执行记录。"""
    value = arguments.get("run_id")

    if not isinstance(value, str):
        return {
            "status": "error",
            "code": "invalid_run_id",
            "message": "run_id 必须是 UUID 字符串。",
        }

    try:
        run_id = str(UUID(value))
    except ValueError:
        return {
            "status": "error",
            "code": "invalid_run_id",
            "message": "run_id 格式错误，请提供完整的问答运行编号。",
        }

    return await call_service("GET", f"/runs/{run_id}")


async def search_knowledge(arguments, context):
    """检索知识库原文，不额外调用生成模型。"""
    payload = {
        "question": arguments["question"],
        "top_k": arguments.get("top_k", 5),
    }
    # 不传 method 时服务端默认纯向量检索，与历史诊断记录保持可比。
    if arguments.get("method"):
        payload["method"] = arguments["method"]

    return await call_service("POST", "/search", json=payload)