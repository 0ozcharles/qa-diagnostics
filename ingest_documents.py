import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import httpx


PROJECT_DIR = Path(__file__).resolve().parent

VERSION = "0.28.1"
REPOSITORY = "https://github.com/encode/httpx"
RAW_BASE = f"https://raw.githubusercontent.com/encode/httpx/{VERSION}"

DOCUMENT_PATHS = [
    "docs/quickstart.md",
    "docs/async.md",
    "docs/environment_variables.md",
    "docs/advanced/clients.md",
    "docs/advanced/authentication.md",
    "docs/advanced/timeouts.md",
    "docs/advanced/resource-limits.md",
    "docs/advanced/proxies.md",
]


def split_sections(text: str, default_title: str) -> list[dict]:
    """按 Markdown 标题切分，保留原文和行号，不在代码块内部切分。"""
    lines = text.splitlines(keepends=True)

    # 每个章节的起始位置和标题
    starts = [(0, default_title)]
    heading_stack = []
    fence = ""

    for index, line in enumerate(lines):
        # 识别 ``` 或 ~~~ 包围的代码块
        marker = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)

        if fence:
            if (
                marker
                and marker.group(1)[0] == fence[0]
                and len(marker.group(1)) >= len(fence)
                and not marker.group(2).strip()
            ):
                fence = ""
            continue

        if marker:
            fence = marker.group(1)
            continue

        heading = re.match(r"^(#{1,6})[ \t]+(.+)", line)
        if not heading:
            continue

        level = len(heading.group(1))
        title = heading.group(2).strip()

        # 保存标题层级，例如 Clients / Configuration
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()

        heading_stack.append((level, title))
        section_title = " / ".join(
            item[1] for item in heading_stack
        )

        if index == 0:
            starts[0] = (0, section_title)
        else:
            starts.append((index, section_title))

    sections = []

    for position, (start, title) in enumerate(starts):
        if position + 1 < len(starts):
            end = starts[position + 1][0]
        else:
            end = len(lines)

        content = "".join(lines[start:end])

        if not content.strip():
            continue

        sections.append({
            "section": title,
            "start_line": start + 1,
            "end_line": end,
            "text": content,
        })

    return sections


def main():
    # 先下载全部文件，下载成功后再生成本地数据集
    downloaded = {}

    with httpx.Client(
        timeout=30,
        follow_redirects=True,
    ) as client:
        for path in [*DOCUMENT_PATHS, "LICENSE.md"]:
            print(f"正在下载：{path}")

            response = client.get(f"{RAW_BASE}/{path}")
            response.raise_for_status()

            if not response.content.strip():
                raise ValueError(f"下载到空文件：{path}")

            downloaded[path] = response.content

    # 内容指纹：文件内容变化时，指纹也会变化
    file_hashes = {
        path: hashlib.sha256(content).hexdigest()
        for path, content in downloaded.items()
    }

    corpus_hash = hashlib.sha256(
        json.dumps(file_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()

    snapshot_id = f"httpx-{VERSION}-{corpus_hash[:12]}-sections-v1"
    output_dir = PROJECT_DIR / "data" / "corpora" / snapshot_id
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 保留官方原始文件，包括许可证
    for path, content in downloaded.items():
        target = raw_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    documents = []
    chunks = []

    for path in DOCUMENT_PATHS:
        text = downloaded[path].decode("utf-8")
        document_id = f"httpx:{VERSION}:{path}"
        source_url = f"{REPOSITORY}/blob/{VERSION}/{path}"

        sections = split_sections(
            text,
            default_title=Path(path).stem,
        )

        documents.append({
            "document_id": document_id,
            "source_url": source_url,
            "raw_path": f"raw/{path}",
            "sha256": file_hashes[path],
            "chunk_count": len(sections),
        })

        for section in sections:
            start = section["start_line"]
            end = section["end_line"]

            chunks.append({
                "chunk_id": (
                    f"{document_id}:{file_hashes[path][:12]}"
                    f":L{start}-L{end}"
                ),
                "document_id": document_id,
                "source_version": VERSION,
                "document_sha256": file_hashes[path],
                "source_url": f"{source_url}#L{start}-L{end}",
                **section,
            })

    # JSONL：每一行都是一个完整的 JSON 对象
    chunks_path = output_dir / "chunks.jsonl"
    chunks_path.write_text(
        "".join(
            json.dumps(chunk, ensure_ascii=False) + "\n"
            for chunk in chunks
        ),
        encoding="utf-8",
    )

    manifest = {
        "snapshot_id": snapshot_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_repository": REPOSITORY,
        "source_version": VERSION,
        "corpus_sha256": corpus_hash,
        "splitter": "markdown_sections_v1",
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "max_chunk_chars": max(
            (len(chunk["text"]) for chunk in chunks),
            default=0,
        ),
        "license_path": "raw/LICENSE.md",
        "documents": documents,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n采集完成：{len(documents)} 篇文档")
    print(f"切分完成：{len(chunks)} 个片段")
    print(f"最大片段：{manifest['max_chunk_chars']} 个字符")
    print(f"数据清单：{manifest_path}")
    print(f"文本片段：{chunks_path}")


if __name__ == "__main__":
    main()