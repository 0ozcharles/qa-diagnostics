"""问答服务的命令行客户端，只用标准库（Python 3.9+）。

    python demo_client.py ask "HTTPX 默认会跟随重定向吗？默认超时又是多少？"
    python demo_client.py trace <run_id>

服务地址默认 http://127.0.0.1:8002（uv run rag_api.py 或 docker compose up），可用环境变量 RAG_API_URL 覆盖。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request

BASE_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8002").rstrip("/")
COLOR = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"
WIDTH = 92  # 一行最多占多少个字符宽度（中文占两个）

BOLD, DIM, RED, GREEN, YELLOW, BLUE, CYAN = "1", "2", "31", "32", "33", "34", "36"
NO_LINE_START = set("，。、；：？！）》」』】,.;:?!)")


def paint(text: str, *codes: str) -> str:
    return f"\033[{';'.join(codes)}m{text}\033[0m" if COLOR and codes else text


def cells(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def wrap(text: str, indent: str = "  ", width: int = WIDTH) -> list[str]:
    """按显示宽度折行：中文字符占两格、可在任意字间断开；英文单词整体换行，超长时才硬断。"""
    limit = width - cells(indent)
    lines = []
    for paragraph in text.replace("\r", "").split("\n"):
        line = ""
        for token in re.findall(r"[!-~]+|\s|.", paragraph):
            # 行首不放逗号、句号这类标点：允许它挂在上一行末尾（最多超出两格）
            if cells(line + token) <= limit or (token in NO_LINE_START and line.strip()):
                line += token
                continue
            if line.strip():
                lines.append(line.rstrip())
            line = ""
            if token.isspace():
                continue
            while cells(token) > limit:
                cut = ""
                for ch in token:
                    if cells(cut + ch) > limit:
                        break
                    cut += ch
                lines.append(cut)
                token = token[len(cut):]
            line = token
        lines.append(line.rstrip())
    while lines and not lines[-1]:
        lines.pop()
    return [indent + line for line in lines]


def shorten(text: str, width: int) -> str:
    text = " ".join(text.split())
    out = ""
    for ch in text:
        if cells(out + ch) > width - 1:
            return out + "…"
        out += ch
    return out


def pad(text: str, width: int) -> str:
    return text + " " * max(0, width - cells(text))


def request(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE_URL + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        sys.exit(f"请求失败（HTTP {exc.code}）：{exc.read().decode('utf-8', 'replace')}")
    except urllib.error.URLError as exc:
        sys.exit(f"连不上 {BASE_URL}（{exc.reason}）。请先启动 rag_api.py 或 docker compose up。")


def cmd_ask(args) -> None:
    r = request("POST", "/ask", {"question": args.question, "retrieval_mode": args.mode})
    t = r["timings"]
    answered = r["status"] == "answered"
    status = paint("已回答", GREEN, BOLD) if answered else paint("证据不足，拒绝回答", YELLOW, BOLD)
    timing = f"检索 {t['retrieval_seconds']:.2f} s · 生成 {t['generation_seconds']:.1f} s · 合计 {t['total_seconds']:.1f} s"
    print(f"{status}  {paint(timing, DIM)}")
    print()
    print(paint("回答", BLUE, BOLD))
    for line in wrap(r["answer"]):
        print(line)
    print()
    if r["citations"]:
        print(paint("引用", BLUE, BOLD) + paint("（服务端已校验：每条引文都是原文中的连续片段）", DIM))
        for c in r["citations"]:
            print(f"  {paint('[' + c['source_id'] + ']', CYAN, BOLD)} {c['section']}")
            print("       " + paint('"' + shorten(c["quote"], WIDTH - 9) + '"', DIM))
    else:
        print(paint("引用", BLUE, BOLD) + paint("  无：检索到的片段里没有能支撑回答的原文", DIM))
    print()
    print(paint(f"run_id  {r['run_id']}", DIM))


def cmd_trace(args) -> None:
    run = request("GET", f"/runs/{args.run_id}")["run"]
    answer = run.get("answer") or {}
    usage = (run.get("api_response") or {}).get("usage") or {}
    retrieval = run.get("retrieval") or {}
    sources = (run.get("model_input") or {}).get("sources") or []
    source_of = {s.get("chunk_id"): s.get("source_id") for s in sources}
    cited = {c.get("source_id") for c in answer.get("citations") or []}

    print(f"{paint('问题', BLUE, BOLD)}  {run.get('query')}")
    summary = (f"{answer.get('status', run.get('status'))} · 引用校验 {run.get('citation_check')} · "
               f"生成 {run.get('generation_elapsed_seconds') or 0:.1f} s / 合计 {run.get('total_elapsed_seconds') or 0:.1f} s · "
               f"tokens {usage.get('prompt_tokens', '?')} → {usage.get('completion_tokens', '?')}")
    print(f"{paint('结果', BLUE, BOLD)}  {summary}")
    print()
    print(f"{paint('检索', BLUE, BOLD)}  {retrieval.get('retrieval_method')} · Top-{retrieval.get('top_k')}"
          + paint("（dense / bm25 为两路各自的名次，- 表示没进前 20）", DIM))
    for r in retrieval.get("results") or []:
        signals = r.get("signals") or {}
        ranks = f"dense {signals.get('dense_rank') or '-':>2}  bm25 {signals.get('bm25_rank') or '-':>2}"
        sid = source_of.get(r.get("chunk_id"))
        mark = paint(f"[{sid}] 被引用", GREEN) if sid in cited else (paint(f"[{sid}]", DIM) if sid else "")
        print(f"  #{r.get('rank')}  {pad(shorten(r.get('section') or '', 44), 44)}  {paint(ranks, DIM)}  {mark}")
    print()
    print(paint("诊断 Agent 通过 GET /runs/{run_id} 读取这份记录，判断失败出在检索、上下文还是生成。", DIM))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask", help="提问（调用大模型生成，需要服务端配置了 DEEPSEEK_API_KEY）")
    a.add_argument("question")
    a.add_argument("--mode", choices=["fast", "enhanced"], default="fast", help="enhanced 会先把问题拆成子问题")
    a.set_defaults(func=cmd_ask)
    t = sub.add_parser("trace", help="查看一次问答的运行记录（不调用大模型）")
    t.add_argument("run_id")
    t.set_defaults(func=cmd_trace)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
