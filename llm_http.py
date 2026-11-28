"""带总时限的大模型 HTTP 调用。

DeepSeek 在排队时会对非流式请求持续返回空行来保持连接，
httpx 的 read timeout 只管"两次收到数据的间隔"，因此永远不会触发，
实测一次评测曾在单个请求上挂住 40 分钟以上。这里做两层保护：

1. 按原始字节（iter_raw，不经过解压缓冲）读取并检查总耗时，超时主动断开；
2. 请求放在守护线程里，主线程 join 设硬上限——即使第 1 层因为任何原因没机会执行，
   主流程也一定能在时限后继续（被放弃的线程随进程退出）。
"""

import threading
from time import perf_counter

import httpx

DEFAULT_DEADLINE_SECONDS = 90.0
DEFAULT_ATTEMPTS = 2
HARD_LIMIT_GRACE_SECONDS = 15.0


class DeadlineExceeded(TimeoutError):
    pass


def _post_once(client: httpx.Client, path: str, body: dict, deadline_seconds: float) -> httpx.Response:
    started = perf_counter()
    with client.stream("POST", path, json=body) as response:
        if response.is_stream_consumed:  # 传输层已读完（如测试用的 MockTransport）
            return response
        chunks = []
        for chunk in response.iter_raw():
            chunks.append(chunk)
            if perf_counter() - started > deadline_seconds:
                raise DeadlineExceeded(f"请求超过 {deadline_seconds:g} 秒仍未完成（服务端可能在排队）")
        # 保留原始头（含 content-encoding），由 httpx 按头部解压原始字节。
        headers = [(k, v) for k, v in response.headers.multi_items() if k.lower() != "transfer-encoding"]
        return httpx.Response(
            response.status_code,
            headers=headers,
            content=b"".join(chunks),
            request=response.request,
        )


def post_json(
    client: httpx.Client,
    path: str,
    body: dict,
    deadline_seconds: float = DEFAULT_DEADLINE_SECONDS,
    attempts: int = DEFAULT_ATTEMPTS,
) -> httpx.Response:
    """POST 并返回已读完的 httpx.Response；超时重试，用尽后抛 DeadlineExceeded。"""
    last_error = None
    for _ in range(attempts):
        outcome = {}

        def target():
            try:
                outcome["response"] = _post_once(client, path, body, deadline_seconds)
            except BaseException as exc:  # 交给主线程处理
                outcome["error"] = exc

        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        worker.join(deadline_seconds + HARD_LIMIT_GRACE_SECONDS)

        if worker.is_alive():
            last_error = DeadlineExceeded(f"请求超过硬上限 {deadline_seconds + HARD_LIMIT_GRACE_SECONDS:g} 秒")
            continue
        if "response" in outcome:
            return outcome["response"]
        error = outcome["error"]
        if isinstance(error, (DeadlineExceeded, httpx.TimeoutException)):
            last_error = error
            continue
        raise error
    raise DeadlineExceeded(f"{attempts} 次尝试均超时：{last_error}")
