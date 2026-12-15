"""来源和模型消息的统一文本格式，供控制台和可选报告回调复用。"""

from __future__ import annotations
from .models import SearchResult


def format_sources(results: list[SearchResult], show_text: bool = False) -> str:
    """把检索结果格式化为带排名、各类分数和可选原文的终端文本。"""
    lines: list[str] = []
    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        scores = []
        if result.retrieval_score is not None:
            scores.append(f"重排={result.score:.3f}")
        if result.fusion_score is not None:
            scores.append(f"RRF={result.fusion_score:.5f}")
        elif result.retrieval_score is not None:
            scores.append(f"召回={result.retrieval_score:.3f}")
        if result.keyword_score is not None:
            scores.append(f"关键词={result.keyword_score:.3f}")
        if result.vector_score is not None:
            scores.append(f"向量={result.vector_score:.3f}")
        if not scores:
            scores.append(f"相关度={result.score:.3f}")
        lines.append(
            f"  [{index}] 《{chunk.book_title}》 / {chunk.chapter_title} ({', '.join(scores)})"
        )
        if result.score_method == "top20_bound_midpoint" and result.score_bounds:
            lower, upper = result.score_bounds
            lines.append(f"      重排分数为区间估计 [{lower:.3f}, {upper:.3f}]，采用区间中点排序。")
        span = result.context_ordinals
        position = f"{span[0] + 1}–{span[1] + 1}" if span else str(chunk.ordinal + 1)
        lines.append(f"      定位：{chunk.href} / 片段 {position}")
        if show_text:
            lines.append("      " + chunk.text.replace("\n", "\n      "))
    return "\n".join(lines)


def format_messages(messages: list[dict[str, str]]) -> str:
    """把实际发送给模型的消息按顺序格式化为可读的调试文本。"""
    roles = {"system": "系统提示词", "user": "用户消息", "assistant": "历史回答"}
    return "\n\n".join(
        (
            f"--- 消息 {number} / role={item['role']}（{roles.get(item['role'], item['role'])}）---\n{item['content']}"
            for number, item in enumerate(messages, 1)
        )
    )
