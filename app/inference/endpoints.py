"""从同一个 BASE_URL 解析常用模型路由。完整端点和版本前缀优先。"""

from __future__ import annotations

from urllib.parse import urlsplit

import httpx

from ..config import ConfigError


def chat_base_url(url: str) -> str:
    """OpenAI 客户端自行追加 /chat/completions。"""
    url = url.rstrip("/")
    if not urlsplit(url).path:
        return url + "/v1"
    return url.removesuffix("/chat/completions")


def endpoints(url: str, *, rerank: bool) -> list[tuple[str, str]]:
    """返回 (适配器, 服务前缀)，所有候选均在用户指定的服务下。"""
    url = url.rstrip("/")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ConfigError("模型 BASE_URL 格式错误。") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
        raise ConfigError("模型 BASE_URL 需要 HTTP(S) 地址且不带查询参数或片段。")

    native = "ollama_qwen3" if rerank else "ollama"
    standard = "rerank_api" if rerank else "openai_compatible"
    native_path = "/api/generate" if rerank else "/api/embed"
    standard_path = "/rerank" if rerank else "/embeddings"
    if parsed.path.endswith(native_path):
        return [(native, url.removesuffix(native_path))]
    if parsed.path.endswith(standard_path):
        return [(standard, url.removesuffix(standard_path))]
    if parsed.path.endswith("/api"):
        return [(native, url.removesuffix("/api")), (standard, url)]
    if parsed.path:
        # Ollama 的 /v1 没有专用重排路由，使用原生生成接口。
        if rerank and port == 11434 and parsed.path == "/v1":
            return [(native, url.removesuffix("/v1"))]
        return [(standard, url)]

    if port == 11434:
        return [(native, url), (standard, url + "/v1")]
    if rerank and parsed.hostname in {"api.cohere.com", "api.cohere.ai"}:
        return [(standard, url + "/v2")]
    return [(standard, url + "/v1"), (standard, url), (native, url)]


def route_missing(exc: Exception) -> bool:
    """仅在路由不存在时尝试下一条。鉴权、超时、模型错误等直接交给上层。"""
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, httpx.HTTPStatusError):
            response = cause.response
            if response.status_code not in (404, 405):
                return False
            detail = response.text[:500].lower()
            return "model" not in detail and "模型" not in detail
        cause = cause.__cause__
    return False
