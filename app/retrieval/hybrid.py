"""BM25 与向量检索的 RRF 融合；不同量纲的原始分数不直接相加。"""

from __future__ import annotations
from dataclasses import replace
from ..models import SearchResult
from ..progress import report_progress, report_sources, stage
from .base import Retriever
from .scope import ChapterScope, ChapterScopeIndex


def reciprocal_rank_fusion(
    keyword: list[SearchResult], vector: list[SearchResult], rank_constant: int = 60
) -> list[SearchResult]:
    """对关键词和向量两路结果按排名做 RRF 融合，去重并保留两路原始分数。"""
    if rank_constant <= 0:
        raise ValueError("RRF 排名常数必须大于 0。")
    merged: dict[str, SearchResult] = {}
    scores: dict[str, float] = {}
    for channel, results in (("keyword", keyword), ("vector", vector)):
        seen: set[str] = set()
        rank = 0
        for result in results:
            key = result.chunk.chunk_id
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + rank)
            previous = merged.get(key, result)
            merged[key] = replace(
                previous,
                keyword_score=result.score if channel == "keyword" else previous.keyword_score,
                vector_score=result.score if channel == "vector" else previous.vector_score,
            )
    ranked = [
        replace(
            result,
            score=scores[key],
            fusion_score=scores[key],
            retrieval_score=None,
            score_method="rrf",
            score_bounds=None,
        )
        for key, result in merged.items()
    ]
    best_ranks: dict[str, int] = {}
    for results in (keyword, vector):
        for rank, result in enumerate(results, 1):
            key = result.chunk.chunk_id
            best_ranks[key] = min(best_ranks.get(key, rank), rank)
    ranked.sort(
        key=lambda item: (-item.score, best_ranks[item.chunk.chunk_id], item.chunk.chunk_id)
    )
    return ranked


class HybridRetriever:
    """同时调用 BM25 与向量检索，按 RRF 融合并支持自动解析章节范围。"""

    def __init__(
        self,
        keyword: Retriever,
        vector: Retriever,
        recall_k: int = 20,
        rank_constant: int = 60,
        *,
        chapter_scope: ChapterScopeIndex | None = None,
    ) -> None:
        """保存两路检索器、召回预算、RRF 常数和可选的章节范围解析器。"""
        if recall_k <= 0 or rank_constant <= 0:
            raise ValueError("召回数量与 RRF 排名常数必须大于 0。")
        self.keyword = keyword
        self.vector = vector
        self.recall_k = recall_k
        self.rank_constant = rank_constant
        self.chapter_scope = chapter_scope

    def __len__(self) -> int:
        """以向量检索器的数量作为混合检索器长度。"""
        return len(self.vector)

    def search(
        self, query: str, top_k: int = 8, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """解析章节范围、并行召回两路结果、执行 RRF 融合并返回所需数量。"""
        if not query.strip() or top_k <= 0:
            raise ValueError("问题不能为空，top_k 必须大于 0。")
        if not len(self):
            return []
        if scope is None and self.chapter_scope is not None:
            scope = self.chapter_scope.resolve(query)
        if scope is not None:
            if scope.chapter_titles == ():
                report_progress("检索范围", f"书库中找不到 {scope.label}")
                return []
            report_progress("检索范围", scope.label)
        options = {"scope": scope} if scope is not None else {}
        count = max(self.recall_k, top_k)
        with stage("关键词检索", f"BM25 查找关键词匹配片段，最多 {count} 个") as state:
            keyword = self.keyword.search(query, count, **options)
            state.result = f"召回 {len(keyword)} 个片段"
        with stage("向量检索", f"本地 embedding + Chroma，最多 {count} 个") as state:
            vector = self.vector.search(query, count, **options)
            state.result = f"召回 {len(vector)} 个片段"
        with stage("混合融合", "按两路排名做 RRF 融合，相同片段只保留一次") as state:
            fused = reciprocal_rank_fusion(keyword, vector, self.rank_constant)
            selected = fused[:top_k]
            displayed = fused[:count]
            state.result = f"合计 {len(keyword) + len(vector)} 条命中，去重后 {len(fused)} 个，展示前 {len(displayed)} 个，送重排 {len(selected)} 个"
        report_sources("混合检索结果", displayed)
        return selected
