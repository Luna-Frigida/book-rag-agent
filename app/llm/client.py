"""OpenAI 兼容的 LLM 客户端。"""

from __future__ import annotations
from typing import Any
from openai import OpenAI
from ..config import Settings
from ..inference.endpoints import chat_base_url


class LLMError(RuntimeError):
    """LLM 请求失败。"""


class LLMClient:
    """对 OpenAI 兼容 Chat Completions 接口的薄封装。"""

    def __init__(self, settings: Settings) -> None:
        """校验 LLM 连接配置并创建使用独立 API Key 与超时的 OpenAI 客户端。"""
        settings.validate_llm()
        self.model = settings.llm_model_id
        self.temperature = settings.llm_temperature
        self._client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=chat_base_url(settings.llm_base_url),
            timeout=settings.llm_timeout,
        )

    def chat(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        """发送消息列表并返回首条非空回复文本，失败时统一抛出 LLMError。"""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature if temperature is None else temperature,
            )
        except Exception as exc:
            raise LLMError(f"LLM 调用失败：{exc}") from exc
        if not response.choices:
            raise LLMError("LLM 返回了空结果。")
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise LLMError("LLM 返回了空文本。")
        return content.strip()
