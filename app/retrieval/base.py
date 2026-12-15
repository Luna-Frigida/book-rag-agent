"""检索器接口。

后续接入向量检索、混合检索或多 Agent 的工具调用时，只要实现这个协议，
RAG 服务层不需要改变。
"""

from __future__ import annotations
from typing import Protocol
from ..models import SearchResult
from .scope import ChapterScope


class Retriever(Protocol):
    """检索器协议：统一问答和 Agent 工具调用所需的搜索与长度接口。"""

    def search(
        self, query: str, top_k: int = 4, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """返回按相关度降序排列的检索结果。"""
        ...

    def __len__(self) -> int:
        """索引中的片段数量。"""
        ...
