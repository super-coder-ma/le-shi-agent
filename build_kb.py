"""把 knowledge/ 目录下的 .md / .txt 文件切分后写入本地索引 kb/kb_index.json。

用法：python build_kb.py            # 增量重建（每次更新知识库内容后都要重新运行）
      python build_kb.py --stats    # 只查看当前索引统计

实现说明：不依赖任何向量数据库，使用字符级 BM25（中文按 2-gram 切分）做检索，
启动快、无需下载模型，kb/ 目录下只有一个 JSON 文件，便于查看与迁移。
"""
import glob
import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")
KB_DIR = os.path.join(BASE_DIR, "kb")
INDEX_PATH = os.path.join(KB_DIR, "kb_index.json")


def chunk(text, size=300, overlap=60):
    """切分策略：
    1. Markdown 按「## / ### 标题」切成语义小节，每个小节带上所属文件标题作为上下文；
    2. 小节过长时再按空行分段，并让相邻段保留 overlap 字的尾部重叠，避免答案被切在边界上。
    """
    text = text.replace("\r\n", "\n").strip()
    # 提取一级标题作为整篇文档的主题前缀
    doc_title = ""
    for line in text.split("\n"):
        if line.startswith("# "):
            doc_title = line.lstrip("# ").strip()
            break

    # 按二级及以下标题切小节
    sections, current = [], ""
    for line in text.split("\n"):
        if re.match(r"^#{2,6}\s", line) and current.strip():
            sections.append(current.strip())
            current = line + "\n"
        else:
            current += line + "\n"
    if current.strip():
        sections.append(current.strip())

    out = []
    for sec in sections:
        prefix = f"【{doc_title}】" if doc_title else ""
        if len(sec) <= size:
            out.append(prefix + sec)
            continue
        # 小节过长：按空行拆，再做尾部重叠
        buf = ""
        parts = []
        for p in (x.strip() for x in sec.split("\n\n") if x.strip()):
            if len(buf) + len(p) + 2 <= size:
                buf = (buf + "\n\n" + p) if buf else p
            else:
                if buf:
                    parts.append(buf)
                buf = p
        if buf:
            parts.append(buf)
        for i, part in enumerate(parts):
            body = part
            if i > 0 and overlap:
                prev_tail = parts[i - 1][-overlap:]
                body = prev_tail + "\n" + part
            out.append(prefix + body)
    return [c for c in out if len(c) >= 20]


def build():
    ids, docs, metas = [], [], []
    paths = sorted(
        glob.glob(os.path.join(KNOWLEDGE_DIR, "*.md")) + glob.glob(os.path.join(KNOWLEDGE_DIR, "*.txt"))
    )
    if not paths:
        print(f"⚠️ 未在 {KNOWLEDGE_DIR} 找到任何 .md / .txt 知识文件。")
        return False

    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        name = os.path.basename(path)
        for i, c in enumerate(chunk(text)):
            ids.append(f"{name}-{i}")
            docs.append(c)
            metas.append({"source": name})

    os.makedirs(KB_DIR, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump({"ids": ids, "documents": docs, "metadatas": metas}, f, ensure_ascii=False, indent=1)

    sources = sorted({m["source"] for m in metas})
    print(f"✅ 知识库构建完成，共写入 {len(ids)} 个片段，来自 {len(sources)} 个文件：")
    for s in sources:
        n = sum(1 for m in metas if m["source"] == s)
        print(f"   - {s}（{n} 段）")
    print(f"📁 索引文件：{INDEX_PATH}")
    return True


def stats():
    if not os.path.exists(INDEX_PATH):
        print("❌ 索引不存在，请先运行：python build_kb.py")
        return
    with open(INDEX_PATH, encoding="utf-8") as f:
        data = json.load(f)
    docs = data.get("documents", [])
    print(f"📊 索引片段数：{len(docs)}，平均长度 {sum(map(len, docs)) // max(len(docs), 1)} 字")


if __name__ == "__main__":
    if "--stats" in sys.argv:
        stats()
    else:
        sys.exit(0 if build() else 1)
