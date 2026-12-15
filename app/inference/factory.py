"""通过 provider 注册适配器；模型替换不改变书库、检索器或调用格式。"""

from __future__ import annotations
from collections.abc import Callable
from ..config import ConfigError, Settings
from .base import EmbeddingModel, RerankModel
from .llama_vulkan import LlamaVulkanReranker
from .ollama import OllamaEmbedding, OllamaQwen3Reranker

EMBEDDING_PROVIDERS: dict[str, Callable[[Settings], EmbeddingModel]] = {"ollama": OllamaEmbedding}
RERANK_PROVIDERS: dict[str, Callable[[Settings], RerankModel]] = {
    "ollama_qwen3": OllamaQwen3Reranker,
    "llamacpp_vulkan_qwen3": LlamaVulkanReranker,
}


def create_embedding_model(settings: Settings) -> EmbeddingModel:
    """按 config.toml 的 embedding.provider 创建对应嵌入模型适配器。"""
    try:
        constructor = EMBEDDING_PROVIDERS[settings.embedding_provider]
    except KeyError as exc:
        raise ConfigError(
            f"未注册的 [embedding].provider：{settings.embedding_provider}（config.toml）。"
        ) from exc
    return constructor(settings)


def create_reranker(settings: Settings) -> RerankModel:
    """按 config.toml 的 rerank.provider 创建对应重排模型适配器。"""
    try:
        constructor = RERANK_PROVIDERS[settings.rerank_provider]
    except KeyError as exc:
        raise ConfigError(
            f"未注册的 [rerank].provider：{settings.rerank_provider}（config.toml）。"
        ) from exc
    return constructor(settings)
