"""利用索引中已有的标题，解析明确写出的章节引用。"""

from __future__ import annotations
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from ..models import Chunk

_NUM = "[0-9零〇一二三四五六七八九十百千万两]{1,12}"
_CHAPTER = (
    f"(?:第\\s*{_NUM}\\s*[章回节]|序章|序言|楔子|前言|终章|尾声|后记|chapter\\s+[0-9]{{1,12}}\\b)"
)
_LEADING = re.compile(
    f"^(?:(?:请)?(?:根据|按照|在|只看|只查)\\s*)?(?:《(?P<book>[^》]+)》\\s*的?\\s*)?(?P<chapter>{_CHAPTER})(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_TITLE = re.compile(f"^{_CHAPTER}", re.IGNORECASE)
_SECOND_REFERENCE = re.compile(
    f"^(?:之后|之前|以前|以后|以来|起|[至到—–~～\\-]|及|和|与|、|以及)|{_CHAPTER}", re.IGNORECASE
)
_DIGITS = dict(zip("零〇一二三四五六七八九两", (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2)))
_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def _canonical(label: str) -> str:
    """把中文数字或阿拉伯数字章节标签规范为可比较的“章:序号”形式。"""
    number = re.search(_NUM, label)
    if number is None:
        return label
    kind = label[-1] if label[-1] in "章回节" else "章"
    value = number.group()
    if not any((unit in value for unit in _UNITS)):
        digits = "".join((str(_DIGITS[c]) if c in _DIGITS else c for c in value))
        return f"{kind}:{int(digits)}"
    total = section = digit = 0
    for c in value:
        if c.isdecimal() or c in _DIGITS:
            digit = digit * 10 + (int(c) if c.isdecimal() else _DIGITS[c])
        elif c == "万":
            total += (section + digit or 1) * 10000
            section = digit = 0
        else:
            section += (digit or 1) * _UNITS[c]
            digit = 0
    return f"{kind}:{total + section + digit}"


@dataclass(frozen=True)
class ChapterScope:
    """章节检索范围，描述允许的章节标题、书籍和最大章节目录。"""

    label: str
    chapter_titles: tuple[str, ...] | None = None
    book_ids: tuple[str, ...] = ()
    max_chapter_index: int | None = None

    def matches(self, chunk: Chunk) -> bool:
        """判断单个片段是否属于当前章节/书籍/剧情上限范围。"""
        return (
            (self.chapter_titles is None or chunk.chapter_title in self.chapter_titles)
            and (not self.book_ids or chunk.book_id in self.book_ids)
            and (self.max_chapter_index is None or chunk.chapter_index <= self.max_chapter_index)
        )

    def chroma_filters(self) -> list[dict]:
        """把章节范围转换为 Chroma where 过滤条件列表。"""
        filters = []
        if self.chapter_titles is not None:
            filters.append({"chapter_title": {"$in": list(self.chapter_titles)}})
        if self.book_ids:
            filters.append({"book_id": {"$in": list(self.book_ids)}})
        if self.max_chapter_index is not None:
            filters.append({"chapter_index": {"$lte": self.max_chapter_index}})
        return filters


class ChapterScopeIndex:
    """从索引标题构建规范化章节映射，并从问题开头解析明确章节引用。"""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        """扫描片段标题，按规范化章节编号记录标题、书名和 book_id。"""
        self.titles: dict[str, set[tuple[str, str, str]]] = {}
        for chunk in chunks:
            match = _TITLE.match(unicodedata.normalize("NFKC", chunk.chapter_title).strip())
            if match:
                self.titles.setdefault(_canonical(match[0]), set()).add(
                    (chunk.chapter_title, chunk.book_title, chunk.book_id)
                )

    def resolve(self, question: str) -> ChapterScope | None:
        """解析问题开头的章节或书名范围；存在多个章节引用时保守地返回 None。"""
        match = _LEADING.match(unicodedata.normalize("NFKC", question).strip())
        if match is None or _SECOND_REFERENCE.search(match["rest"].lstrip(" ，,：:")):
            return None
        if not self.titles:
            return None
        chapter, book = (match["chapter"], (match["book"] or "").strip())
        entries = self.titles.get(_canonical(chapter), ())
        resolved = [
            (title, book_id)
            for title, book_title, book_id in entries
            if not book or unicodedata.normalize("NFKC", book_title) == book
        ]
        return ChapterScope(
            f"《{book}》{chapter}" if book else chapter,
            tuple(sorted({title for title, _ in resolved})),
            tuple(sorted({book_id for _, book_id in resolved})) if book else (),
        )
