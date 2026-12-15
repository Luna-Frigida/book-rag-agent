"""Chroma 持久化分块和向量，按处理配置隔离集合、按书籍版本过滤。

每批 upsert 可续建。JSON 清单只在整书成功后提交，查询只接受清单中的
revision，未完成导入和旧版本即使仍在 Chroma 中，也不会混入检索结果。
"""

from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any
import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np
from ..inference.base import EmbeddingModel, normalize_vectors
from ..models import Chunk, SearchResult
from ..progress import stage
from .scope import ChapterScope


def vector_id(chunk: Chunk) -> str:
    """由块 ID 与检索文本生成稳定的 SHA-256 向量记录 ID。"""
    return hashlib.sha256((chunk.chunk_id + "\x00" + chunk.search_text).encode()).hexdigest()


def book_revisions(chunks: list[Chunk]) -> dict[str, str]:
    """按书籍聚合所有块的向量 ID，生成用于过滤旧版本和未完成导入的 revision。"""
    grouped: dict[str, list[str]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.book_id, []).append(vector_id(chunk))
    return {
        book_id: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        for book_id, ids in grouped.items()
    }


class ChromaStore:
    """Chroma 持久化存储封装：隔离集合、按 revision 查询、批量写入和过滤。"""

    def __enter__(self) -> "ChromaStore":
        """进入上下文时返回存储对象。"""
        return self

    def __exit__(self, *args: object) -> None:
        """退出上下文时关闭 Chroma 客户端。"""
        self.close()

    def close(self) -> None:
        """关闭底层 Chroma 客户端，释放本地持久化文件句柄。"""
        self.client.close()

    def __init__(
        self, directory: Path, collection_prefix: str, signature: str, dimensions: int
    ) -> None:
        """打开持久化目录，按集合前缀与管线签名创建或复用余弦空间集合。"""
        directory.mkdir(parents=True, exist_ok=True)
        self.dimensions = dimensions
        self.client = chromadb.PersistentClient(
            path=str(directory.resolve()), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection_name = f"{collection_prefix}_{signature[:24]}"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={"pipeline_signature": signature, "dimensions": dimensions},
            configuration={"hnsw": {"space": "cosine"}},
        )
        metadata = self.collection.metadata or {}
        if (
            metadata.get("pipeline_signature") != signature
            or metadata.get("dimensions") != dimensions
        ):
            raise RuntimeError(
                "Chroma 集合配置不一致，请修改 config.toml 的 [chroma].collection 后重新建库。"
            )

    def existing_ids(self, chunks: list[Chunk]) -> set[str]:
        """分批查询集合中已经存在的向量 ID，用于增量续建。"""
        ids = [vector_id(chunk) for chunk in chunks]
        existing: set[str] = set()
        for start in range(0, len(ids), 256):
            result = self.collection.get(ids=ids[start : start + 256], include=[])
            existing.update(result["ids"])
        return existing

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray, revisions: dict[str, str]) -> None:
        """校验向量矩阵并批量写入向量、正文和带 revision 的 metadata。"""
        matrix = normalize_vectors(vectors, self.dimensions)
        if len(matrix) != len(chunks):
            raise ValueError("Chroma 分块与向量数量不一致。")
        if not chunks:
            return
        metadata = []
        for chunk in chunks:
            values: dict[str, Any] = chunk.to_dict()
            values["revision"] = revisions[chunk.book_id]
            values.pop("text")
            metadata.append(values)
        self.collection.upsert(
            ids=[vector_id(chunk) for chunk in chunks],
            embeddings=matrix.tolist(),
            documents=[chunk.text for chunk in chunks],
            metadatas=metadata,
        )

    def query(
        self,
        query_vector: np.ndarray,
        active_revisions: list[str],
        top_k: int,
        min_similarity: float,
        *,
        scope: ChapterScope | None = None,
    ) -> list[SearchResult]:
        """按活跃 revision 和章节范围查询相似向量，按余弦相似度阈值过滤结果。"""
        if not active_revisions or (scope is not None and scope.chapter_titles == ()):
            return []
        filters = {"revision": {"$in": active_revisions}}
        if scope is not None:
            scope_filters = scope.chroma_filters()
            if scope_filters:
                filters = {"$and": [filters, *scope_filters]}
        result = self.collection.query(
            query_embeddings=normalize_vectors([query_vector], self.dimensions).tolist(),
            n_results=top_k,
            where=filters,
            include=["metadatas", "documents", "distances"],
        )
        hits: list[SearchResult] = []
        for metadata, text, distance in zip(
            result["metadatas"][0], result["documents"][0], result["distances"][0]
        ):
            score = float(np.clip(1.0 - distance, -1, 1))
            if score >= min_similarity:
                hits.append(
                    SearchResult(
                        Chunk.from_dict({**metadata, "text": text}), score, vector_score=score
                    )
                )
        return hits


class ChromaRetriever:
    """把嵌入模型和 ChromaStore 封装成统一 Retriever 接口。"""

    def __init__(
        self,
        store: ChromaStore,
        chunks: list[Chunk],
        embedder: EmbeddingModel,
        min_similarity: float = 0.0,
    ) -> None:
        """保存向量存储、片段统计、活跃 revision 和相似度阈值。"""
        self.store = store
        self.embedder = embedder
        self.count = len(chunks)
        self.revisions = list(book_revisions(chunks).values())
        self.min_similarity = min_similarity

    def __len__(self) -> int:
        """返回可检索片段的数量。"""
        return self.count

    def search(
        self, query: str, top_k: int = 4, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """将问题向量化后查询 Chroma，返回带向量分数的命中片段。"""
        if not query.strip() or top_k <= 0:
            raise ValueError("问题不能为空，top_k 必须大于 0。")
        if not self.count:
            return []
        with stage("问题向量化", "调用本地 embedding 模型生成本次问题向量") as state:
            vector = self.embedder.embed_query(query)
            state.result = f"向量维度 {self.embedder.dimensions}"
        with stage("Chroma 查询", "搜索已持久化的书籍向量") as state:
            hits = self.store.query(
                vector, self.revisions, min(top_k, self.count), self.min_similarity, scope=scope
            )
            state.result = f"得到 {len(hits)} 个片段"
        return hits
