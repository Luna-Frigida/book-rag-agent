"""兼容旧导入路径；统一模型入口已移至 app.inference。"""
from ..inference.base import EmbeddingError, normalize_vectors
from ..inference.factory import create_embedding_model as EmbeddingClient

__all__ = ["EmbeddingClient", "EmbeddingError", "normalize_vectors"]
