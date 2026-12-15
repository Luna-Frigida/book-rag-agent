"""索引文件的读写。"""

from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from ..models import Book, BookIndex, BookRecord, Chunk


class IndexStore:
    """本地 JSON 索引清单的加载、原子保存与幂等入库。"""

    def __init__(self, index_file: Path | str) -> None:
        """保存索引清单文件路径。"""
        self.index_file = Path(index_file)

    def load(self) -> BookIndex:
        """读取索引 JSON 并恢复 BookIndex；文件不存在时返回空索引。"""
        if not self.index_file.exists():
            return BookIndex()
        try:
            data = json.loads(self.index_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"索引读取失败：{self.index_file}") from exc
        return BookIndex.from_dict(data)

    def save(self, index: BookIndex) -> None:
        """先写临时文件再原子替换正式索引，避免中断留下半写文件。"""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.index_file.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(index.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.index_file)

    def ingest(self, book: Book, chunks: list[Chunk], pipeline_signature: str = "") -> BookIndex:
        """按 source_path 幂等替换旧版本，然后写回磁盘。"""
        index = self.load()
        index.chunks = [
            chunk
            for chunk in index.chunks
            if chunk.book_id != book.book_id
            and (not _same_source(index, chunk.book_id, book.source_path))
        ]
        index.books = [
            record
            for record in index.books
            if record.book_id != book.book_id
            and Path(record.source_path).resolve() != Path(book.source_path).resolve()
        ]
        record = BookRecord(
            book_id=book.book_id,
            title=book.title,
            author=book.author,
            source_path=book.source_path,
            chapter_count=len(book.chapters),
            chunk_count=len(chunks),
            ingested_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            pipeline_signature=pipeline_signature,
        )
        index.books.append(record)
        index.chunks.extend(chunks)
        index.chunks.sort(key=lambda chunk: (chunk.book_id, chunk.ordinal))
        self.save(index)
        return index


def _same_source(index: BookIndex, book_id: str, source_path: str) -> bool:
    """判断旧索引中的某个 book_id 是否对应给定的源文件路径。"""
    for record in index.books:
        if record.book_id == book_id:
            try:
                return Path(record.source_path).resolve() == Path(source_path).resolve()
            except OSError:
                return record.source_path == source_path
    return False
