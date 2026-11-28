import json
from pathlib import Path
import httpx
from getpass import getpass
from qa_diagnostics.tools import get_failure_case
from datetime import datetime
# 找到当前脚本所在的文件夹
project_dir = Path(__file__).resolve().parent

# 读取 JSON 文件，转换成 Python 字典
cases_path = project_dir / "eval_cases.json"
cases = json.loads(cases_path.read_text(encoding="utf-8"))
def build_prompt(case_id: str) -> str:
    return f"""
请调用 get_failure_case 工具查询 {case_id}，仅根据该案例返回的证据判断历史回答。

判定规则：
- supported：证据支持历史回答。
- contradicted：证据与历史回答明确冲突。
- insufficient_evidence：证据不足以支持或否定历史回答。
- not_found：工具明确返回案例不存在。

最终只输出一个 JSON 对象，不要 Markdown 代码围栏或额外说明。
JSON 必须包含以下字段：
- case_id：本次查询的案例编号。
- verdict：上述四个英文判定值之一。
- evidence：引用数组，每项包含 document_id 和 quote，quote 必须是对应文档的连续原文。
- reason：简短说明判定依据。

如果返回了文档，至少引用一条，并说明它是否能回答问题。
如果判定需要结合多份文档，必须引用所有必要的证据，并在 reason 中说明这些证据如何共同支持判定。
如果案例不存在，evidence 返回空数组。
不要编造证据，也不要把证据不足直接判成回答错误。
""".strip()
def login_deerflow(client: httpx.Client):
    email = input("DeerFlow 登录邮箱：").strip()
    password = getpass("DeerFlow 登录密码：")

    response = client.post(
        "/api/v1/auth/login/local",
        data={
            "username": email,
            "password": password,
            "remember_me": "false",
        },
    )

    if response.is_error:
        print("登录失败：", response.status_code, response.text)

    response.raise_for_status()

    csrf_token = client.cookies.get("csrf_token")
    if not csrf_token:
        raise RuntimeError("登录后没有取得 CSRF Token")

    client.headers["X-CSRF-Token"] = csrf_token

def ask_deerflow(prompt: str, client: httpx.Client):
    # 第一次请求：为当前案例创建独立对话
    response = client.post(
        "/api/threads",
        json={"assistant_id": "lead_agent"},
    )

    if response.is_error:
        print("HTTP 状态码：", response.status_code)
        print("服务器返回：", response.text)

    response.raise_for_status()
    thread_id = response.json()["thread_id"]

    # 第二次请求：发送问题，等待 Agent 完成
    response = client.post(
        f"/api/threads/{thread_id}/runs/wait",
        json={
            "assistant_id": "lead_agent",
            "input": {
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            },
            "context": {
                "thread_id": thread_id,
                "thinking_enabled": False,
                "is_plan_mode": False,
                "subagent_enabled": False,
            },
        },
    )

    if response.is_error:
        print("HTTP 状态码：", response.status_code)
        print("服务器返回：", response.text)

    response.raise_for_status()
    state = response.json()

    # HTTP 请求成功，也要检查 Agent 是否执行成功
    if state.get("status") in {"error", "timeout", "interrupted"}:
        raise RuntimeError(
            f"Agent 执行失败：{state.get('error') or state['status']}"
        )

    # 倒序查找最后一条有正文、且未请求调用工具的模型消息
    for message in reversed(state.get("messages", [])):
        if (
            message.get("type") == "ai"
            and not message.get("tool_calls")
            and message.get("content")
        ):
            return message["content"]

    raise RuntimeError("没有取得最终回答，请检查 DeerFlow 服务日志。")
def check_evidence(case_id: str, result: dict) -> list[str]:
    # 从本地案例库读取原始数据
    case = get_failure_case(case_id)
    evidence = result.get("evidence")

    # evidence 必须是列表，不能缺失或写成字符串
    if not isinstance(evidence, list):
        return ["evidence 必须是数组"]

    # 案例不存在时，不应该出现任何引用
    if case["status"] == "not_found":
        if evidence:
            return ["案例不存在，但模型返回了引用"]
        return []

    # 建立“文档编号 → 原文”的对应关系
    documents = {
        doc["document_id"]: doc["text"]
        for doc in case["retrieved_documents"]
    }

    # 按当前评测要求：有文档时至少引用一条
    if documents and not evidence:
        return ["案例有文档，但模型没有提供引用"]

    errors = []

    for index, item in enumerate(evidence, start=1):
        if not isinstance(item, dict):
            errors.append(f"第 {index} 条引用必须是对象")
            continue

        document_id = item.get("document_id")
        quote = item.get("quote")

        # 检查引用的文档是否属于当前案例
        if not isinstance(document_id, str) or document_id not in documents:
            errors.append(f"第 {index} 条引用的文档编号无效：{document_id}")
            continue

        # 空字符串不能算有效引用
        if not isinstance(quote, str) or not quote.strip():
            errors.append(f"第 {index} 条引用的 quote 必须是非空字符串")
            continue

        # 检查引用是否为对应文档中的连续原文
        if quote not in documents[document_id]:
            errors.append(
                f"第 {index} 条引用不是文档 {document_id} 的连续原文"
            )

    return errors
passed_count = 0
evaluation_results = []
run_started_at = datetime.now().astimezone()

with httpx.Client(
    base_url="http://127.0.0.1:8001",
    timeout=180,
    trust_env=False,
) as client:
    # 整批评测只登录一次
    login_deerflow(client)

    for case_id, expected_verdict in cases.items():
        print(f"正在评测 {case_id}……")

        prompt = build_prompt(case_id)
        answer = ask_deerflow(prompt, client)
        result = json.loads(answer)

        if not isinstance(result, dict):
            raise ValueError(f"{case_id} 返回的 JSON 不是对象")

        # 第一项：案例编号和判定是否正确
        actual_verdict = result.get("verdict")
        verdict_passed = (
            result.get("case_id") == case_id
            and actual_verdict == expected_verdict
        )

        # 第二项：引用是否通过校验
        evidence_errors = check_evidence(case_id, result)
        evidence_passed = len(evidence_errors) == 0

        # 两项都通过，该案例才算通过
        passed = verdict_passed and evidence_passed

        if passed:
            passed_count += 1

        evaluation_results.append({
            "case_id": case_id,
            "expected_verdict": expected_verdict,
            "actual_verdict": actual_verdict,
            "verdict_passed": verdict_passed,
            "evidence_passed": evidence_passed,
            "passed": passed,
            "evidence_errors": evidence_errors,
            "prompt": prompt,
            "agent_result": result,
        })

        print(
            f"{case_id} | 预期：{expected_verdict} "
            f"| 实际：{actual_verdict} "
            f"| 判定：{'PASS' if verdict_passed else 'FAIL'} "
            f"| 引用：{'PASS' if evidence_passed else 'FAIL'} "
            f"| 总体：{'PASS' if passed else 'FAIL'}"
        )

        for error in evidence_errors:
            print(f"  引用问题：{error}")

print(f"评测完成：通过 {passed_count}/{len(cases)}")
# 所有案例评测结束后，生成整批报告
report = {
    "started_at": run_started_at.isoformat(),
    "finished_at": datetime.now().astimezone().isoformat(),
    "total_cases": len(cases),
    "passed_cases": passed_count,
    "results": evaluation_results,
}

# 创建报告目录，已存在时不会报错
reports_dir = project_dir / "reports"
reports_dir.mkdir(exist_ok=True)

# 每次使用不同文件名，保留历史报告
report_name = (
    f"eval-{run_started_at.strftime('%Y%m%d-%H%M%S-%f')}.json"
)
report_path = reports_dir / report_name

report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"评测报告已保存：{report_path}")