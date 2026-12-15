"""使用 Ollama 原生接口进行向量化和重排。

Embedding 使用 /api/embed；Qwen3 Reranker 使用原始官方提示和 yes/no
概率，保留 top-20 缺失概率的上下界，不把生成文本当作重排分数。
"""

from __future__ import annotations
import hashlib
import json
import math
from typing import Any
import httpx
import numpy as np
from ..config import Settings
from ..prompts import EMBEDDING_QUERY_INSTRUCTION, build_embedding_query_prompt, qwen3_rerank_prompt
from .base import EmbeddingError, ModelError, RerankError, RerankResult, normalize_vectors


class OllamaTransport:
    """Ollama HTTP 传输层：统一携带鉴权头、屏蔽系统代理并转换错误。"""

    def __init__(
        self, base_url: str, timeout: float, client: Any = None, api_key: str = ""
    ) -> None:
        """保存服务地址和鉴权头；未传入客户端时创建不走系统代理的 httpx 客户端。"""
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = (
            client if client is not None else httpx.Client(timeout=timeout, trust_env=False)
        )

    def post(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        """向 Ollama 路由发送 JSON 请求，校验响应并把底层异常转换为 ModelError。"""
        try:
            if self.headers:
                response = self.client.post(
                    self.base_url + route, json=payload, headers=self.headers
                )
            else:
                response = self.client.post(self.base_url + route, json=payload)
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status >= 500:
                raise ModelError(f"Ollama 服务暂时不可用（HTTP {status}）") from exc
            if status in (401, 403):
                raise ModelError(f"Ollama 鉴权失败（HTTP {status}），请检查密钥和访问权限") from exc
            try:
                detail = str(exc.response.json().get("error", ""))[:400]
            except (ValueError, AttributeError):
                detail = "请检查服务地址与模型名称。"
            raise ModelError(f"Ollama HTTP {exc.response.status_code}：{detail}") from exc
        except httpx.RequestError as exc:
            raise ModelError(
                "无法连接模型服务或请求超时，请检查 .env 中的 BASE_URL 以及本地模型是否已启动。"
            ) from exc
        except ValueError as exc:
            raise ModelError("Ollama 没有返回有效 JSON。") from exc
        if not isinstance(result, dict) or result.get("error"):
            raise ModelError(f"Ollama 返回错误：{str(result)[:400]}")
        return result


class OllamaEmbedding:
    """通过 Ollama /api/embed 生成带签名的归一化文档与查询向量。"""

    def __init__(self, settings: Settings, transport: OllamaTransport | None = None) -> None:
        """校验 Embedding 配置并建立传输层及用于缓存隔离的模型签名。"""
        settings.validate_embedding()
        self.settings = settings
        self.dimensions = settings.embedding_dimensions
        self.batch_size = settings.embedding_batch_size
        self.model = settings.embedding_model
        self.transport = transport or OllamaTransport(
            settings.embedding_base_url,
            settings.embedding_timeout,
            api_key=settings.embedding_api_key,
        )
        if self.dimensions is None:
            self.dimensions = self.embed_documents(["test"]).shape[1]
        self.use_query_instruction = "qwen3" in self.model.casefold()
        self.signature = hashlib.sha256(
            json.dumps(
                {
                    "provider": "ollama",
                    "model": self.model,
                    "dimensions": self.dimensions,
                    "base_url": settings.embedding_base_url.rstrip("/"),
                    "query_instruction": EMBEDDING_QUERY_INSTRUCTION if self.use_query_instruction else "",
                    "num_ctx": settings.model_context_length,
                    "document_format": "book-chapter-text-v1",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """按批生成文档向量，各批结果纵向拼接为完整矩阵。"""
        return self._embed(texts, self.settings.model_keep_alive)

    def _embed(self, texts: list[str], keep_alive: str | int) -> np.ndarray:
        """分批请求 Ollama Embedding 接口，并校验返回数量、维度与有限性。"""
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        if any((not isinstance(text, str) or not text.strip() for text in texts)):
            raise ValueError("Embedding 输入必须是非空文本列表。")
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                result = self.transport.post(
                    "/api/embed",
                    {
                        "model": self.model,
                        "input": batch,
                        "truncate": False,
                        "options": {"num_ctx": self.settings.model_context_length},
                        "keep_alive": keep_alive,
                    },
                )
                vectors = normalize_vectors(result.get("embeddings"), self.dimensions)
            except ModelError as exc:
                raise EmbeddingError(str(exc)) from exc
            if len(vectors) != len(batch):
                raise EmbeddingError("Ollama 返回的向量数量与文本数量不一致。")
            batches.append(vectors)
        return np.vstack(batches)

    def embed_query(self, query: str) -> np.ndarray:
        """仅对 Qwen3 模型添加检索指令。"""
        if not query.strip():
            raise ValueError("问题不能为空。")
        text = build_embedding_query_prompt(query) if self.use_query_instruction else query
        keep_alive = self.settings.model_keep_alive
        if self.settings.rerank_enabled and self.settings.rerank_provider == "llamacpp_vulkan_qwen3":
            keep_alive = 0
        return self._embed([text], keep_alive)[0]


def _yes_probability(yes: float, no: float) -> float:
    """用数值稳定的逻辑函数把 yes/no 对数概率差转换为 yes 概率。"""
    difference = no - yes
    if difference >= 0:
        exponential = math.exp(-difference)
        return exponential / (1 + exponential)
    return 1 / (1 + math.exp(difference))


def score_yes_no(response: dict[str, Any], index: int, strict: bool) -> RerankResult:
    """从 Ollama 返回的首 token 概率计算相关性分数；缺少一侧概率时给出区间估计。"""
    try:
        first = response["logprobs"][0]
        alternatives = first.get("top_logprobs", [])
        scores = {item["token"]: float(item["logprob"]) for item in [first, *alternatives]}
        if not scores or any((not math.isfinite(value) or value > 0 for value in scores.values())):
            raise ValueError("non-finite logprob")
        if "yes" in scores and "no" in scores:
            lower = upper = _yes_probability(scores["yes"], scores["no"])
            method = "exact_yes_no"
        else:
            if "yes" not in scores and "no" not in scores:
                raise RerankError("Ollama 没有返回 yes 或 no 的 token 概率")
            if strict:
                raise RerankError("严格模式要求同时返回 yes 和 no 的 token 概率，当前缺少其中一个")
            if not alternatives:
                raise RerankError("Ollama 没有返回候选 token，无法估算缺失的概率")
            cutoff = min((float(item["logprob"]) for item in alternatives))
            if "yes" in scores:
                lower, upper = (_yes_probability(scores["yes"], cutoff), 1.0)
            else:
                lower, upper = (0.0, _yes_probability(cutoff, scores["no"]))
            method = "top20_bound_midpoint"
        return RerankResult(index, (lower + upper) / 2, method, (lower, upper))
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise RerankError("Ollama 返回的重排 token 概率无效，不能计算相关性。") from exc


class OllamaQwen3Reranker:
    """通过 Ollama /api/generate 获取 Qwen3 Reranker 的 yes/no 概率并排序。"""

    def __init__(self, settings: Settings, transport: OllamaTransport | None = None) -> None:
        """校验 Rerank 配置并创建使用该组独立连接信息的传输层。"""
        settings.validate_rerank()
        self.settings = settings
        self.transport = transport or OllamaTransport(
            settings.rerank_base_url, settings.rerank_timeout, api_key=settings.rerank_api_key
        )

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        """校验查询和文档，逐条评分后按相关度降序返回前 top_n 条。"""
        if not query.strip() or any(
            (not isinstance(doc, str) or not doc.strip() for doc in documents)
        ):
            raise ValueError("重排查询和文档必须为非空文本。")
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n 必须大于 0。")
        ranked = self._score_documents(query, documents, self.settings.rerank_num_gpu)
        ranked.sort(key=lambda item: (-item.relevance_score, item.index))
        return ranked if top_n is None else ranked[:top_n]

    def _score_documents(
        self, query: str, documents: list[str], gpu_layers: int
    ) -> list[RerankResult]:
        """拼接官方 Qwen3 重排提示并读取首 token 概率，严格模式下校验 GPU 输出。"""
        ranked: list[RerankResult] = []
        for index, document in enumerate(documents):
            prompt = qwen3_rerank_prompt(EMBEDDING_QUERY_INSTRUCTION, query, document)
            try:
                result = self.transport.post(
                    "/api/generate",
                    {
                        "model": self.settings.rerank_model,
                        "prompt": prompt,
                        "raw": True,
                        "stream": False,
                        "truncate": False,
                        "shift": False,
                        "logprobs": True,
                        "top_logprobs": 20,
                        "options": {
                            "num_predict": 1,
                            "num_ctx": self.settings.model_context_length,
                            "num_gpu": gpu_layers,
                            "temperature": 0,
                            "top_k": 0,
                            "top_p": 1.0,
                            "min_p": 0.0,
                            "repeat_penalty": 1.0,
                        },
                        "keep_alive": self.settings.model_keep_alive,
                    },
                )
            except ModelError as exc:
                raise RerankError(str(exc)) from exc
            if gpu_layers > 0:
                generated = result.get("response")
                if not isinstance(generated, str) or generated.strip().casefold() not in {
                    "yes",
                    "no",
                }:
                    raise RerankError("Ollama GPU 重排生成了异常 token，预期为 yes 或 no")
            ranked.append(score_yes_no(result, index, self.settings.rerank_strict))
        return ranked
