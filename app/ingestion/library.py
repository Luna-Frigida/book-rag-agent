"""书籍增量同步、旧 JSON 迁移和 Chroma 向量入库。"""

from __future__ import annotations
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from ..config import Settings
from ..inference.base import EmbeddingModel, RerankModel
from ..inference.factory import create_embedding_model, create_reranker
from ..models import BookIndex, Chunk
from ..progress import stage
from ..retrieval.bm25 import BM25Index
from ..retrieval.chroma_store import ChromaRetriever, ChromaStore, book_revisions, vector_id
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.index_store import IndexStore
from ..retrieval.reranking import RerankingRetriever
from ..retrieval.scope import ChapterScopeIndex
from .loaders import LOADER_VERSION, load_book, resolve_book_files
from .text_splitter import SPLITTER_VERSION, build_chunks


class LibraryIndexer:
    """书库索引编排器：增量解析书籍、补建 Chroma 向量并组装检索器。"""

    def __enter__(self) -> "LibraryIndexer":
        """进入上下文时返回自身，便于 with 语句管理 Chroma 客户端。"""
        return self

    def __exit__(self, *args: object) -> None:
        """退出上下文时关闭 Chroma 客户端，释放本地文件句柄。"""
        self.close()

    def close(self) -> None:
        """关闭已打开的 Chroma 存储连接，并清空延迟创建的引用。"""
        if self._vectors is not None:
            self._vectors.close()
            self._vectors = None

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingModel | None = None,
        report: Callable[[str], None] = print,
        reranker: RerankModel | None = None,
    ) -> None:
        """保存配置和组件，计算只包含解析、切块和嵌入参数的管线签名。"""
        self.settings = settings
        self.embedder = embedder if embedder is not None else create_embedding_model(settings)
        self._reranker = reranker
        self.store = IndexStore(settings.index_file)
        self.report = report
        self.pipeline_signature = hashlib.sha256(
            json.dumps(
                {
                    "loader": LOADER_VERSION,
                    "splitter": SPLITTER_VERSION,
                    "chunk_size": settings.chunk_size,
                    "overlap": settings.chunk_overlap,
                    "embedding": self.embedder.signature,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self._vectors: ChromaStore | None = None

    @property
    def reranker(self) -> RerankModel:
        """延迟创建并缓存重排模型，避免仅导入书籍时占用重排资源。"""
        if self._reranker is None:
            self._reranker = create_reranker(self.settings)
        return self._reranker

    @property
    def vectors(self) -> ChromaStore:
        """延迟打开并缓存对应管线签名的 Chroma 向量集合。"""
        if self._vectors is None:
            self._vectors = ChromaStore(
                self.settings.chroma_path,
                self.settings.chroma_collection,
                self.pipeline_signature,
                self.embedder.dimensions,
            )
        return self._vectors

    def _ensure_vectors(self, chunks: list[Chunk]) -> None:
        """只对缺失向量按批补建，已完成批次可复用，支持中断后继续。"""
        if not chunks:
            return
        existing = self.vectors.existing_ids(chunks)
        missing = [chunk for chunk in chunks if vector_id(chunk) not in existing]
        revisions = book_revisions(chunks)
        if missing:
            self.report(f"本地向量入库：需要处理 {len(missing)} 块，已完成的批次直接复用。")
            size = self.embedder.batch_size
            for start in range(0, len(missing), size):
                batch = missing[start : start + size]
                self.vectors.upsert(
                    batch,
                    self.embedder.embed_documents([chunk.search_text for chunk in batch]),
                    revisions,
                )
                completed = min(start + size, len(missing))
                if start == 0 or (start // size + 1) % 10 == 0 or completed == len(missing):
                    self.report(f"本地向量生成：{completed}/{len(missing)}")

    def sync(self, path: Path | str | None = None) -> BookIndex:
        """整书向量成功后才提交 JSON；Chroma 中未提交的批次可在下次续建。"""
        self.settings.ensure_data_dirs()
        index = self.store.load()
        files = set(resolve_book_files(path if path is not None else self.settings.books_dir))
        if path is None:
            for record in index.books:
                source = Path(record.source_path)
                if source.is_file():
                    files.add(source.resolve())
                elif record.pipeline_signature != self.pipeline_signature:
                    self.report(
                        f"原文件已不在：{record.title}；沿用旧分块生成本地向量。放回原书可应用新分块参数。"
                    )
        for source in sorted(files):
            book_id = hashlib.sha1(source.read_bytes()).hexdigest()[:16]
            record = next(
                (item for item in index.books if Path(item.source_path).resolve() == source), None
            )
            if (
                record
                and record.book_id == book_id
                and (record.pipeline_signature == self.pipeline_signature)
            ):
                chunks = [chunk for chunk in index.chunks if chunk.book_id == record.book_id]
                if chunks and len(chunks) == record.chunk_count:
                    self._ensure_vectors(chunks)
                    self.report(f"复用 Chroma 索引：《{record.title}》（{len(chunks)} 块）")
                    continue
            self.report(f"正在解析：{source.name}")
            book = load_book(source)
            chunks = build_chunks(book, self.settings.chunk_size, self.settings.chunk_overlap)
            if not chunks:
                raise ValueError(f"《{book.title}》没有可入库的正文。")
            self.report(
                f"《{book.title}》：{len(book.chapters)} 章，{len(chunks)} 块；正在使用本地模型建库。"
            )
            self._ensure_vectors(chunks)
            index = self.store.ingest(book, chunks, self.pipeline_signature)
            self.report(f"已入库：《{book.title}》")
        if path is None:
            self._ensure_vectors(index.chunks)
        return index

    def load_retriever(self, index: BookIndex | None = None) -> RerankingRetriever:
        """校验索引与向量完整性，构建 BM25、向量、混合和重排四层检索器。"""
        if index is None:
            index = self.store.load()
        for record in index.books:
            if (
                record.pipeline_signature != self.pipeline_signature
                and Path(record.source_path).is_file()
            ):
                raise RuntimeError("书库索引需要迁移，请输入 /ingest 并选择全部导入。")
        if len(self.vectors.existing_ids(index.chunks)) != len(index.chunks):
            raise RuntimeError("Chroma 向量尚未完成或模型配置已变更，请用 /ingest 导入或续建。")
        with stage(
            "关键词索引", f"准备 {len(index.chunks)} 个片段的 BM25 倒排索引，本次会话复用"
        ) as state:
            keyword = BM25Index(index.chunks)
            state.result = "关键词索引就绪"
        vector = ChromaRetriever(
            self.vectors, index.chunks, self.embedder, self.settings.min_similarity
        )
        chapter_scope = (
            ChapterScopeIndex(index.chunks) if self.settings.quality_mode == "enhanced" else None
        )
        hybrid = HybridRetriever(
            keyword,
            vector,
            self.settings.retrieval_k,
            self.settings.rrf_constant,
            chapter_scope=chapter_scope,
        )
        return RerankingRetriever(hybrid, self.reranker, self.settings.rerank_k)
