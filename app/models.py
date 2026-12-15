"""项目中的基础数据模型。

这一层不依赖 OpenAI、索引实现或 CLI，后续接入多 Agent / Tools 时
可以继续复用这些不可变的数据结构。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chapter:
    """书籍中的一个章节，与文件格式无关。"""

    index: int
    title: str
    href: str
    text: str


@dataclass(frozen=True)
class Book:
    """解析后的书。book_id 由原始文件内容计算，便于幂等更新。"""

    book_id: str
    title: str
    author: str
    source_path: str
    chapters: list[Chapter] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    """知识库中的最小检索单元。"""

    chunk_id: str
    book_id: str
    book_title: str
    chapter_index: int
    chapter_title: str
    href: str
    ordinal: int
    text: str

    @property
    def search_text(self) -> str:
        """用于检索的文本，把章节标题也纳入匹配范围。"""
        return f"书名：{self.book_title}\n章节：{self.chapter_title}\n正文：{self.text}"

    def to_dict(self) -> dict[str, Any]:
        """把检索块转换为可写入 JSON 索引和 Chroma metadata 的字典。"""
        return {
            "chunk_id": self.chunk_id,
            "book_id": self.book_id,
            "book_title": self.book_title,
            "chapter_index": self.chapter_index,
            "chapter_title": self.chapter_title,
            "href": self.href,
            "ordinal": self.ordinal,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        """从索引字典恢复 Chunk，并为旧数据补上可选字段默认值。"""
        return cls(
            chunk_id=str(data["chunk_id"]),
            book_id=str(data["book_id"]),
            book_title=str(data["book_title"]),
            chapter_index=int(data["chapter_index"]),
            chapter_title=str(data["chapter_title"]),
            href=str(data.get("href", "")),
            ordinal=int(data["ordinal"]),
            text=str(data["text"]),
        )


@dataclass(frozen=True)
class BookRecord:
    """索引中的书籍元数据。"""

    book_id: str
    title: str
    author: str
    source_path: str
    chapter_count: int
    chunk_count: int
    ingested_at: str
    pipeline_signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        """把书籍索引元数据转换为 JSON 兼容字典。"""
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "source_path": self.source_path,
            "chapter_count": self.chapter_count,
            "chunk_count": self.chunk_count,
            "ingested_at": self.ingested_at,
            "pipeline_signature": self.pipeline_signature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BookRecord":
        """从索引字典恢复书籍元数据并做基础类型转换。"""
        return cls(
            book_id=str(data["book_id"]),
            title=str(data["title"]),
            author=str(data.get("author", "")),
            source_path=str(data.get("source_path", "")),
            chapter_count=int(data.get("chapter_count", 0)),
            chunk_count=int(data.get("chunk_count", 0)),
            ingested_at=str(data.get("ingested_at", "")),
            pipeline_signature=str(data.get("pipeline_signature", "")),
        )


@dataclass
class BookIndex:
    """持久化索引：书籍元数据 + 所有检索块。"""

    books: list[BookRecord] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """把全部书籍元数据和检索块打包为带版本号的索引字典。"""
        return {
            "version": INDEX_VERSION,
            "books": [book.to_dict() for book in self.books],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BookIndex":
        """校验索引版本后恢复书籍列表与检索块列表。"""
        if int(data.get("version", 0)) not in (1, INDEX_VERSION):
            raise ValueError(
                f"索引版本不兼容（期望 {INDEX_VERSION}，实际 {data.get('version')}）。请重新执行 ingest。"
            )
        return cls(
            books=[BookRecord.from_dict(item) for item in data.get("books", [])],
            chunks=[Chunk.from_dict(item) for item in data.get("chunks", [])],
        )


INDEX_VERSION = 2


@dataclass(frozen=True)
class SearchResult:
    """一次检索命中的结果。"""

    chunk: Chunk
    score: float
    retrieval_score: float | None = None
    score_method: str = "cosine"
    score_bounds: tuple[float, float] | None = None
    keyword_score: float | None = None
    vector_score: float | None = None
    fusion_score: float | None = None
    context_ordinals: tuple[int, int] | None = None
