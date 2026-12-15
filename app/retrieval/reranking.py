"""统一的两阶段检索器：召回候选片段，再使用模型重排。"""

from __future__ import annotations
import math
from dataclasses import replace
from ..inference.base import RerankError, RerankModel
from ..models import SearchResult
from ..progress import report_sources, report_warning, stage
from .base import Retriever
from .scope import ChapterScope


class RerankingRetriever:
    """两阶段检索器：先召回候选片段，再调用重排模型重新评分和截断。"""

    def __init__(self, retriever: Retriever, reranker: RerankModel, candidate_k: int = 12) -> None:
        """保存底层检索器、重排模型和候选片段数量。"""
        self.retriever = retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def __len__(self) -> int:
        """返回底层检索器的片段总数。"""
        return len(self.retriever)

    def search(
        self, query: str, top_k: int = 4, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """召回候选、校验重排索引和分数区间，替换分数后返回前 top_k 条。"""
        if not query.strip() or top_k <= 0:
            raise ValueError("问题不能为空，top_k 必须大于 0。")
        options = {"scope": scope} if scope is not None else {}
        candidates = self.retriever.search(query, max(self.candidate_k, top_k), **options)
        if not candidates:
            return []
        with stage("重排", f"为 {len(candidates)} 个候选片段评分", announce_start=False) as state:
            try:
                selected = self._rerank(query, candidates)[:top_k]
            except Exception as exc:
                # 只隔离重排调用与返回值校验。保留完整的原始融合顺序和分数。
                reason = str(exc) if isinstance(exc, RerankError) else type(exc).__name__
                report_warning("重排警告", f"重排失败（{reason}），本次使用 RRF 融合结果。")
                selected = candidates[:top_k]
                state.result = f"已回退至 RRF，保留 {len(selected)} 个片段"
                report_sources("RRF 最终结果", selected)
                return selected
            state.result = f"保留 {len(selected)} 个片段供回答使用"
        report_sources("重排最终结果", selected)
        return selected

    def _rerank(self, query: str, candidates: list[SearchResult]) -> list[SearchResult]:
        ranked = self.reranker.rerank(query, [item.chunk.search_text for item in candidates])
        if len(ranked) != len(candidates) or {item.index for item in ranked} != set(
            range(len(candidates))
        ):
            raise RerankError("重排模型返回的文档索引不完整或重复。")
        results: list[SearchResult] = []
        for item in ranked:
            lower, upper = item.score_bounds
            if (
                not all(
                    (math.isfinite(value) for value in (item.relevance_score, lower, upper))
                )
                or not 0 <= lower <= item.relevance_score <= upper <= 1
            ):
                raise RerankError("重排模型返回了无效的相关度或估计区间。")
            source = candidates[item.index]
            results.append(
                replace(
                    source,
                    score=item.relevance_score,
                    retrieval_score=source.score,
                    score_method=item.score_method,
                    score_bounds=item.score_bounds,
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results
