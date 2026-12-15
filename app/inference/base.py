"""业务层只依赖此处协议，不依赖 Ollama 的 HTTP 格式。"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Protocol
import numpy as np


class ModelError(RuntimeError):
    """模型推理或返回内容错误。"""


class EmbeddingError(ModelError):
    """向量模型调用或向量结果格式错误。"""

    pass


class RerankError(ModelError):
    """重排模型调用或重排结果格式错误。"""

    pass


@dataclass(frozen=True)
class RerankResult:
    """单条文档的重排结果，包含原始索引、相关度、评分方法和置信区间。"""

    index: int
    relevance_score: float
    score_method: str
    score_bounds: tuple[float, float]


class EmbeddingModel(Protocol):
    """嵌入模型协议：向量维度、批大小、集合签名及文档/查询向量接口。"""

    dimensions: int
    batch_size: int
    signature: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """为文档文本列表生成归一化的向量矩阵。"""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """为单条查询文本生成归一化的查询向量。"""
        ...


class RerankModel(Protocol):
    """重排模型协议：对查询和候选文档列表打分并按相关度排序。"""

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        """返回文档重排结果；可按 top_n 只保留前若干条。"""
        ...


def normalize_vectors(values: Any, dimensions: int | None) -> np.ndarray:
    """把模型返回值转为二维有限浮点矩阵并逐行做 L2 归一化。"""
    try:
        vectors = np.asarray(values, dtype=np.float32)
    except (ValueError, TypeError, OverflowError) as exc:
        raise EmbeddingError("模型返回了无效向量数字。") from exc
    if vectors.ndim != 2 or not vectors.shape[1]:
        raise EmbeddingError("模型未返回有效的二维向量矩阵。")
    if dimensions is not None and vectors.shape[1] != dimensions:
        raise EmbeddingError(f"向量维度不匹配，预期 {dimensions}，收到 {vectors.shape}。")
    if not np.isfinite(vectors).all():
        raise EmbeddingError("向量包含 NaN 或无穷值。")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise EmbeddingError("模型返回了零向量或无效范数。")
    return vectors / norms
