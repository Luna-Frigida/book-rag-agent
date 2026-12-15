"""通过 provider 注册适配器；模型替换不改变书库、检索器或调用格式。"""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import replace
from ..config import ConfigError, Settings
from ..progress import report_progress
from .base import EmbeddingError, EmbeddingModel, RerankError, RerankModel, RerankResult
from .endpoints import endpoints, route_missing
from .compatible import OpenAIEmbedding, RerankAPI
from .llama_vulkan import LlamaVulkanReranker
from .ollama import OllamaEmbedding, OllamaQwen3Reranker

EMBEDDING_PROVIDERS: dict[str, Callable[[Settings], EmbeddingModel]] = {
    "ollama": OllamaEmbedding,
    "openai_compatible": OpenAIEmbedding,
}
RERANK_PROVIDERS: dict[str, Callable[[Settings], RerankModel]] = {
    "rerank_api": RerankAPI,
    "ollama_qwen3": OllamaQwen3Reranker,
    "llamacpp_vulkan_qwen3": LlamaVulkanReranker,
}


def create_embedding_model(settings: Settings) -> EmbeddingModel:
    """自动识别协议和向量维度，仍支持旧版显式指定的适配器。"""
    if settings.embedding_provider == "auto":
        settings.validate_embedding()
        choices = endpoints(settings.embedding_base_url, rerank=False)
        for provider, url in choices:
            resolved = replace(
                settings, embedding_provider=provider, embedding_base_url=url,
                embedding_dimensions=None,
            )
            try:
                model = EMBEDDING_PROVIDERS[provider](resolved)
            except EmbeddingError as exc:
                if (provider, url) == choices[-1] or not route_missing(exc):
                    raise
                continue
            if settings.embedding_dimensions and settings.embedding_dimensions != model.dimensions:
                raise EmbeddingError(
                    f"向量维度不匹配，实际为 {model.dimensions}。请移除 [embedding].dimensions 以自动检测。"
                )
            report_progress("向量模型", f"已识别 {provider}，向量维度 {model.dimensions}")
            return model
    try:
        constructor = EMBEDDING_PROVIDERS[settings.embedding_provider]
    except KeyError as exc:
        raise ConfigError(
            f"未注册的 [embedding].provider：{settings.embedding_provider}（config.toml）。"
        ) from exc
    return constructor(settings)


def create_reranker(settings: Settings) -> RerankModel | None:
    """按 config.toml 的 rerank.provider 创建对应重排模型适配器。"""
    if not settings.rerank_enabled:
        return None
    if settings.rerank_provider == "auto":
        return AutoReranker(settings)
    try:
        constructor = RERANK_PROVIDERS[settings.rerank_provider]
    except KeyError as exc:
        raise ConfigError(
            f"未注册的 [rerank].provider：{settings.rerank_provider}（config.toml）。"
        ) from exc
    return constructor(settings)


class AutoReranker:
    """用首批真实候选确认路由，成功后复用，避免额外重排请求。"""

    def __init__(self, settings: Settings) -> None:
        settings.validate_rerank()
        self.settings = settings
        self.choices = endpoints(settings.rerank_base_url, rerank=True)
        self.model: RerankModel | None = None

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        if self.model is not None:
            return self.model.rerank(query, documents, top_n)
        for provider, url in self.choices:
            resolved = replace(self.settings, rerank_provider=provider, rerank_base_url=url)
            model = RERANK_PROVIDERS[provider](resolved)
            try:
                results = model.rerank(query, documents, top_n)
            except RerankError as exc:
                if (provider, url) == self.choices[-1] or not route_missing(exc):
                    raise
                continue
            if documents:
                self.model = model
                report_progress("重排模型", f"已识别 {provider}")
            return results
        raise RerankError("找不到可用的重排接口。")
