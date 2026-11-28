# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28,<1"]
# ///
"""采集中文劳动社保法律法规，按"条"切分，生成带版本哈希的语料快照。

来源：GitHub 镜像 LawRefBook/Laws（固定 commit，可复现）。文本以国家法律法规数据库
（https://flk.npc.gov.cn）为准；法律、行政法规文本不适用著作权法（《著作权法》第五条）。

切分规则：
- 每一"条"是一个片段，section 带上法律名称与章节路径，例如
  "中华人民共和国劳动合同法 / 第四章 劳动合同的解除和终止 / 第三十九条"；
- 一条可能有多个自然段（款），整条保留，不拆开；
- 文件开头的通过与修正记录单独成一个片段（"制定与修改"）；
- 正文之后的附表（如个人所得税税率表）单独成片段，不并入最后一条。

用法：
    uv run ingest_laws.py
    RAG_CORPUS=cnlaw uv run semantic_search.py   # 建立向量索引
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

PROJECT_DIR = Path(__file__).resolve().parent

REPOSITORY = "https://github.com/LawRefBook/Laws"
COMMIT = "dbd245370eb7a0bd2319bce04df5b45f71310467"
RAW_BASE = f"https://raw.githubusercontent.com/LawRefBook/Laws/{COMMIT}"

# (镜像中的路径, 英文短名)；文件名里的日期是该版本的公布 / 修正日期。
DOCUMENTS = [
    ("社会法/劳动法(2018-12-29).md", "labor-law"),
    ("社会法/劳动合同法(2012-12-28).md", "labor-contract-law"),
    ("行政法规/劳动合同法实施条例(2008-09-18).md", "labor-contract-law-regulation"),
    ("诉讼与非诉讼程序法/劳动争议调解仲裁法(2007-12-29).md", "labor-dispute-arbitration-law"),
    ("社会法/就业促进法(2015-04-24).md", "employment-promotion-law"),
    ("社会法/社会保险法(2018-12-29).md", "social-insurance-law"),
    ("行政法规/工伤保险条例(2010-12-20).md", "work-injury-insurance-regulation"),
    ("行政法规/失业保险条例(1999-01-22).md", "unemployment-insurance-regulation"),
    ("行政法规/职工带薪年休假条例(2007-12-14).md", "paid-annual-leave-regulation"),
    ("行政法规/女职工劳动保护特别规定(2012-04-28).md", "female-employee-protection-regulation"),
    ("行政法规/住房公积金管理条例(2026-08-10).md", "housing-provident-fund-regulation"),
    ("经济法/个人所得税法(2018-08-31).md", "individual-income-tax-law"),
    ("行政法规/个人所得税法实施条例(2018-12-18).md", "individual-income-tax-law-regulation"),
    ("行政法规/劳动保障监察条例(2004-11-01).md", "labor-security-supervision-regulation"),
]

DOMAIN = "劳动社保法律法规"
SPLITTER = "law_articles_v1"

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

ARTICLE = re.compile(r"^第([零〇一二三四五六七八九十百千两]+)条(之[一二三四五六七八九十]+)?(?=[ 　]|$)")
HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$")
APPENDIX = re.compile(r"^(附件|附表|附录|\S{0,20}表[一二三四五六七八九十]+[（(])")
INFO_END = "<!-- INFO END -->"


def cn_to_int(text: str) -> int:
    """中文数字转整数，支持到千位，例如 "一百零五" → 105、"十一" → 11。"""
    total, digit = 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            digit = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            total += (digit or 1) * _CN_UNITS[ch]
            digit = 0
        else:
            raise ValueError(f"无法识别的中文数字：{text}")
    return total + digit


def split_articles(text: str, fallback_title: str) -> list[dict]:
    """按"条"切分法律文本，保留原文与行号（行号从 1 开始，end_line 含）。"""
    lines = text.splitlines(keepends=True)
    title = fallback_title
    for line in lines:
        m = HEADING.match(line.rstrip("\n"))
        if m and len(m.group(1)) == 1:
            title = m.group(2)
            break

    info_end = next((i for i, line in enumerate(lines) if line.strip() == INFO_END), None)
    body_start = info_end + 1 if info_end is not None else 0

    # 每个起点：(行号, 类型, section, 条号, 条文标签)
    starts: list[tuple[int, str, str, int | None, str | None]] = []
    stack: list[tuple[int, str]] = []
    for i in range(body_start, len(lines)):
        line = lines[i].rstrip("\n")
        heading = HEADING.match(line)
        if heading:
            level = len(heading.group(1))
            if level == 1:
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2)))
            starts.append((i, "heading", " / ".join([title, *(t for _, t in stack)]), None, None))
            continue
        article = ARTICLE.match(line)
        if article:
            label = article.group(0)
            number = None if article.group(2) else cn_to_int(article.group(1))
            section = " / ".join([title, *(t for _, t in stack), label])
            starts.append((i, "article", section, number, label))
            continue
        if APPENDIX.match(line):
            starts.append((i, "appendix", f"{title} / {line.strip()}", None, None))

    segments = []
    if info_end is not None and "".join(lines[:info_end]).strip():
        segments.append((0, info_end, "preamble", f"{title} / 制定与修改", None, None))
    first = starts[0][0] if starts else len(lines)
    if "".join(lines[body_start:first]).strip():
        segments.append((body_start, first, "preface", f"{title} / 序言", None, None))
    for pos, (start, kind, section, number, label) in enumerate(starts):
        end = starts[pos + 1][0] if pos + 1 < len(starts) else len(lines)
        segments.append((start, end, kind, section, number, label))

    chunks = []
    for start, end, kind, section, number, label in segments:
        content = "".join(lines[start:end])
        body = "".join(lines[start + 1:end]) if kind == "heading" else content
        if not body.strip():
            continue  # 只有章节标题、后面紧跟第一条的情况
        # 去掉片段末尾空行，行号与原文保持对应
        stripped = content.rstrip()
        end_line = start + stripped.count("\n") + 1
        chunks.append({
            "section": section,
            "kind": kind,
            "article": label,
            "article_no": number,
            "start_line": start + 1,
            "end_line": end_line,
            "text": stripped + "\n",
        })
    return chunks


def check_numbering(chunks: list[dict], document: str) -> list[str]:
    """条号应从 1 开始逐条递增；返回发现的问题（空列表表示正常）。"""
    numbers = [c["article_no"] for c in chunks if c["kind"] == "article" and c["article_no"] is not None]
    problems = []
    if numbers and numbers[0] != 1:
        problems.append(f"{document}：第一条编号为 {numbers[0]}")
    for prev, cur in zip(numbers, numbers[1:]):
        if cur != prev + 1:
            problems.append(f"{document}：第 {prev} 条之后是第 {cur} 条")
    return problems


def main():
    import httpx

    downloaded = {}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for path, _ in DOCUMENTS:
            print(f"正在下载：{path}")
            response = client.get(f"{RAW_BASE}/{quote(path)}")
            response.raise_for_status()
            if not response.content.strip():
                raise ValueError(f"下载到空文件：{path}")
            downloaded[path] = response.content

    file_hashes = {path: hashlib.sha256(content).hexdigest() for path, content in downloaded.items()}
    corpus_hash = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode("utf-8")).hexdigest()
    snapshot_id = f"cnlaw-labor-{COMMIT[:7]}-{corpus_hash[:12]}-articles-v1"
    output_dir = PROJECT_DIR / "data" / "corpora" / snapshot_id
    raw_dir = output_dir / "raw"

    documents, chunks, problems = [], [], []
    for path, slug in DOCUMENTS:
        text = downloaded[path].decode("utf-8")
        version_date = re.search(r"\((\d{4}-\d{2}-\d{2})\)", path).group(1)
        document_id = f"cnlaw:{slug}@{version_date}"
        source_url = f"{REPOSITORY}/blob/{COMMIT}/{quote(path)}"
        sections = split_articles(text, fallback_title=Path(path).stem)
        problems += check_numbering(sections, path)
        if "<!--" in text.replace(INFO_END, ""):
            problems.append(f"{path}：正文中还有 HTML 注释，需要检查切分结果")
        documents.append({
            "document_id": document_id,
            "title": sections[0]["section"].split(" / ")[0] if sections else Path(path).stem,
            "version_date": version_date,
            "source_url": source_url,
            "raw_path": f"raw/{path}",
            "sha256": file_hashes[path],
            "chunk_count": len(sections),
            "article_count": sum(c["kind"] == "article" for c in sections),
        })
        for section in sections:
            start, end = section["start_line"], section["end_line"]
            chunks.append({
                "chunk_id": f"{document_id}:{file_hashes[path][:12]}:L{start}-L{end}",
                "document_id": document_id,
                "source_version": version_date,
                "document_sha256": file_hashes[path],
                "source_url": f"{source_url}#L{start}-L{end}",
                **section,
            })

    if problems:
        print("\n切分检查发现问题：")
        for p in problems:
            print(f"- {p}")
        raise SystemExit("请先检查以上问题，语料未写入。")

    for path, content in downloaded.items():
        target = raw_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    (output_dir / "chunks.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8"
    )
    manifest = {
        "snapshot_id": snapshot_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "domain": DOMAIN,
        "language": "zh",
        "source_repository": REPOSITORY,
        "source_version": COMMIT,
        "corpus_sha256": corpus_hash,
        "splitter": SPLITTER,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "article_count": sum(c["kind"] == "article" for c in chunks),
        "max_chunk_chars": max(len(c["text"]) for c in chunks),
        "license_note": (
            "法律、行政法规文本不适用著作权法（《著作权法》第五条）。镜像仓库未声明许可证，仅用于获取文本；"
            "以国家法律法规数据库 https://flk.npc.gov.cn 为准。"
        ),
        "known_gaps": ["个人所得税法的两张税率表在镜像中只有标题与注释，没有表格正文。"],
        "documents": documents,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    kinds = {}
    for c in chunks:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(f"\n采集完成：{len(documents)} 部法律法规，{len(chunks)} 个片段 {kinds}")
    print(f"最大片段：{manifest['max_chunk_chars']} 个字符")
    print(f"语料目录：data/corpora/{snapshot_id}")


if __name__ == "__main__":
    main()
