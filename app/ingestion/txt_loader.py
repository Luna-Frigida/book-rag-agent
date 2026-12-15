"""TXT 书籍解析：编码识别、章节标题及行号来源。"""

from __future__ import annotations
import hashlib
import re
from pathlib import Path
from ..models import Book, Chapter

_HEADING = re.compile(
    "^(?:第[零〇一二三四五六七八九十百千万两\\d]+[章节卷部篇回集](?:\\s*.*)?|(?:chapter|part|book)\\s+(?:\\d+|[ivxlcdm]+)\\b.*|(?:序章|序言|前言|楔子|引子|尾声|后记|终章|附录)(?:\\s.*)?)$",
    re.IGNORECASE,
)


def _decode(raw: bytes) -> str:
    """按 BOM 或候选编码识别并解码 TXT 字节内容。"""
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return raw.decode("utf-32")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("TXT 编码无法识别，请保存为 UTF-8、GB18030 或带 BOM 的 UTF-16。")


def parse_txt(path: Path | str) -> Book:
    """解析 TXT，按章节标题拆分内容并记录章节标题和源行号。"""
    source = Path(path).resolve()
    raw = source.read_bytes()
    text = _decode(raw)
    if "\x00" in text:
        raise ValueError(f"TXT 包含二进制内容或无 BOM 的 UTF-16：{source.name}")
    chapters: list[Chapter] = []
    title = "正文"
    start_line = 1
    lines: list[str] = []

    def flush() -> None:
        """把已收集的章节行写入章节列表，跳过空白内容。"""
        content = "\n".join(lines).strip()
        if content:
            chapters.append(Chapter(len(chapters), title, f"{source.name}#L{start_line}", content))

    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if len(stripped) <= 80 and _HEADING.fullmatch(stripped):
            flush()
            title, start_line, lines = (stripped, line_number, [stripped])
        else:
            lines.append(line)
    flush()
    if not chapters:
        raise ValueError(f"TXT 没有可读取的正文：{source.name}")
    return Book(hashlib.sha1(raw).hexdigest()[:16], source.stem, "", str(source), chapters)
