"""OpenAI Embeddings 与 Cohere 风格的批量 Rerank 接口。"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx
from httpx import Client
import numpy as np

from ..config import Settings
from .base import EmbeddingError, ModelError, RerankError, RerankResult, normalize_vectors


def _post(
    client: Client, route: str, payload: dict[str, Any], error: type[ModelError]
) -> dict[str, Any]:
    """只暴露状态和错误类型，避免把鉴权信息或书籍内容带进日志。"""
    try:
        response = client.post(route, json=payload)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        raise error(f"{route} 请求失败（HTTP {exc.response.status_code}）") from exc
    except httpx.TimeoutException as exc:
        raise error(f"{route} 请求超时") from exc
    except (httpx.RequestError, httpx.InvalidURL) as exc:
        raise error(f"{route} 服务连接失败，请检查 BASE_URL 和服务状态") from exc
    except ValueError as exc:
        raise error(f"{route} 未返回有效 JSON") from exc
    if not isinstance(data, dict) or data.get("error"):
        raise error(f"{route} 未返回有效结果")
    return data


class OpenAIEmbedding:
    """按输入下标还原批次顺序，直接发送问题原文，不附加 Qwen3 指令。"""

    def __init__(self, settings: Settings) -> None:
        settings.validate_embedding()
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self.batch_size = settings.embedding_batch_size
        url = settings.embedding_base_url.rstrip("/")
        self.client = Client(
            base_url=url,
            headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
            timeout=settings.embedding_timeout,
        )
        if self.dimensions is None:
            self.dimensions = self.embed_documents(["test"]).shape[1]
        self.signature = hashlib.sha256(
            json.dumps(
                {
                    "provider": "openai_compatible",
                    "model": self.model,
                    "dimensions": self.dimensions,
                    "base_url": url,
                    "document_format": "book-chapter-text-v1",
                    "query_format": "raw",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding 输入必须是非空文本列表。")
        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            result = _post(
                self.client, "/embeddings", {"model": self.model, "input": batch}, EmbeddingError
            )
            rows = result.get("data")
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise EmbeddingError("Embedding 返回的向量数量与输入不一致。")
            vectors = {}
            for row in rows:
                index = row.get("index") if isinstance(row, dict) else None
                if type(index) is not int or not 0 <= index < len(batch) or index in vectors:
                    raise EmbeddingError("Embedding 返回的下标无效或重复。")
                vectors[index] = row.get("embedding")
            ordered = [vectors[i] for i in range(len(batch))]
            batches.append(normalize_vectors(ordered, self.dimensions))
        return np.vstack(batches)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_documents([query])[0]


class RerankAPI:
    """一次发送整批候选，读取 results 中的 index 和 relevance_score。"""

    def __init__(self, settings: Settings) -> None:
        settings.validate_rerank()
        self.model = settings.rerank_model
        self.client = Client(
            base_url=settings.rerank_base_url,
            headers={"Authorization": f"Bearer {settings.rerank_api_key}"},
            timeout=settings.rerank_timeout,
        )

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        if not query.strip() or any(not isinstance(doc, str) or not doc.strip() for doc in documents):
            raise ValueError("重排查询和文档必须为非空文本。")
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n 必须大于 0。")
        if not documents:
            return []
        count = len(documents) if top_n is None else min(top_n, len(documents))
        result = _post(
            self.client,
            "/rerank",
            {"model": self.model, "query": query, "documents": documents, "top_n": count},
            RerankError,
        )
        rows = result.get("results")
        if not isinstance(rows, list) or len(rows) != count:
            raise RerankError("重排结果数量与请求不符。")
        ranked = []
        seen = set()
        for row in rows:
            index = row.get("index") if isinstance(row, dict) else None
            if type(index) is not int or not 0 <= index < len(documents) or index in seen:
                raise RerankError("重排结果的文档下标无效或重复。")
            seen.add(index)
            score = row.get("relevance_score")
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise RerankError("重排结果的 relevance_score 必须是 0 到 1 之间的数值。")
            ranked.append(RerankResult(index, score, "rerank_api", (score, score)))
        return sorted(ranked, key=lambda item: (-item.relevance_score, item.index))
