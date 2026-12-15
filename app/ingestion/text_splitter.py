"""章节内按段落、句子切块；长度单位是字符，不把字符数冒充 token 数。"""

from __future__ import annotations
import re
from ..models import Book, Chunk

SPLITTER_VERSION = "book-boundaries-v2"
_SENTENCE_END = re.compile("[。！？!?；;][”’\\\"']*|[.!?][\\\"']*(?=\\s|$)")


def _boundary(text: str, start: int, limit: int, minimum: int) -> int:
    """优先在后 40% 预算内找段末，其次句末、空格，最后硬切。"""
    region = text[start:limit]
    for pattern in ("\\n+", _SENTENCE_END, "\\s+"):
        ends = [
            start + match.end()
            for match in re.finditer(pattern, region)
            if start + match.end() >= minimum
        ]
        if ends:
            return ends[-1]
    return limit


def _overlap_start(text: str, start: int, end: int, overlap: int) -> int:
    """为下一文本块计算带重叠的起点，优先落在段落或句子的自然边界。"""
    if not overlap:
        return end
    lower = max(start + 1, end - overlap)
    region = text[lower:end]
    boundaries = [
        lower + match.end()
        for match in re.finditer("\\n+|[。！？!?；;][”’\\\"']*|[.!?](?=\\s)", region)
        if lower + match.end() <= end - max(1, overlap // 2)
    ]
    return boundaries[0] if boundaries else lower


def split_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """优先完整段句；过短尾块通过提前调整前一块边界来平衡。

    小章节本身允许短块。只规范换行和横向空白，不删除正文。
    无法在预算内找到段句边界的超长句子，才按字符切开。
    """
    if chunk_size < 50:
        raise ValueError("chunk_size 至少为 50。")
    if not 0 <= overlap <= chunk_size // 3:
        raise ValueError("overlap 必须在 0 到 chunk_size 的 1/3 之间。")
    text = re.sub("[ \\t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    min_tail = max(1, int(chunk_size * 0.3))
    while len(text) - start > chunk_size:
        limit = start + chunk_size
        if len(text) - limit < min_tail:
            limit = len(text) - min_tail
        minimum = start + int((limit - start) * 0.6)
        end = _boundary(text, start, limit, minimum)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = _overlap_start(text, start, end, overlap)
    final = text[start:].strip()
    if final:
        chunks.append(final)
    return chunks


def build_chunks(book: Book, chunk_size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """按章节切分书籍并为每个文本块生成全局唯一的块 ID 与定位元数据。"""
    chunks: list[Chunk] = []
    for chapter in book.chapters:
        for piece in split_text(chapter.text, chunk_size, overlap):
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{book.book_id}:{ordinal:05d}",
                    book_id=book.book_id,
                    book_title=book.title,
                    chapter_index=chapter.index,
                    chapter_title=chapter.title,
                    href=chapter.href,
                    ordinal=ordinal,
                    text=piece,
                )
            )
    return chunks
