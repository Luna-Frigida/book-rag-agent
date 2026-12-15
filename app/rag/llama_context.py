"""用 LlamaIndex 的前后节点关系补足重排命中的书籍原文。"""

from __future__ import annotations
from collections.abc import Iterable
from dataclasses import replace
from llama_index.core.postprocessor import PrevNextNodePostprocessor
from llama_index.core.schema import NodeRelationship, NodeWithScore, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from ..models import Chunk, SearchResult
from .service import _format_source, build_context


def _position(chunk: Chunk) -> tuple[str, int, str, int]:
    """返回用于排序和判断相邻关系的章节内位置元组。"""
    return (chunk.book_id, chunk.chapter_index, chunk.href, chunk.ordinal)


def _adjacent(left: Chunk, right: Chunk) -> bool:
    """判断两个片段是否属于同一本书、同一章节、同一文档且序号紧邻。"""
    before, after = (_position(left), _position(right))
    return before[:3] == after[:3] and before[3] + 1 == after[3]


class LlamaIndexContext:
    """对每个种子查找前后各一块，按剩余预算加入同章原文。"""

    def __init__(self, chunks: Iterable[Chunk], overlap: int) -> None:
        """为片段建立双向前后节点关系，并初始化 LlamaIndex 前后文后处理器。"""
        ordered = sorted(chunks, key=_position)
        self.chunks = {chunk.chunk_id: chunk for chunk in ordered}
        self.overlap = overlap
        nodes = [TextNode(id_=chunk.chunk_id, text=chunk.text) for chunk in ordered]
        for i, (left, right) in enumerate(zip(ordered, ordered[1:])):
            if _adjacent(left, right):
                nodes[i].relationships[NodeRelationship.NEXT] = nodes[i + 1].as_related_node_info()
                nodes[i + 1].relationships[NodeRelationship.PREVIOUS] = nodes[
                    i
                ].as_related_node_info()
        self.store = SimpleDocumentStore()
        self.store.add_documents(nodes)
        self.postprocessor = PrevNextNodePostprocessor(
            docstore=self.store, num_nodes=1, mode="both"
        )

    def build(
        self, results: list[SearchResult], max_chars: int, *, reserve_neighbors: bool = False
    ) -> tuple[str, list[SearchResult]]:
        """先保留重排命中的锚点，再按预算补入同章前后相邻片段并合并重叠文本。"""
        original_context, original_anchors = build_context(results, max_chars)
        anchors = original_anchors
        if not anchors:
            return (original_context, anchors)
        if reserve_neighbors:
            first_length = len(_format_source(1, anchors[0]))
            anchor_budget = min(max_chars, max(first_length, max_chars * 2 // 3))
            _, anchors = build_context(results, anchor_budget)
        selected = {anchor.chunk.chunk_id: anchor.chunk for anchor in anchors}
        combined = self._combine(selected, anchors)
        if len(_render(combined)) > max_chars:
            return (original_context, anchors)
        for anchor in anchors:
            node = self.store.get_node(anchor.chunk.chunk_id, raise_error=False)
            if node is None:
                continue
            neighbors = self.postprocessor.postprocess_nodes(
                [NodeWithScore(node=node, score=anchor.score)]
            )
            for neighbor in sorted(
                neighbors, key=lambda hit: _position(self.chunks[hit.node.node_id])
            ):
                chunk_id = neighbor.node.node_id
                if chunk_id in selected:
                    continue
                selected[chunk_id] = self.chunks[chunk_id]
                expanded = self._combine(selected, anchors)
                if len(_render(expanded)) <= max_chars:
                    combined = expanded
                else:
                    del selected[chunk_id]
        if reserve_neighbors:
            anchor_ids = {anchor.chunk.chunk_id for anchor in anchors}
            for candidate in results:
                chunk_id = candidate.chunk.chunk_id
                if chunk_id in anchor_ids:
                    continue
                already_included = chunk_id in selected
                selected[chunk_id] = candidate.chunk
                trial_anchors = [*anchors, candidate]
                trial = self._combine(selected, trial_anchors)
                if len(_render(trial)) <= max_chars:
                    anchors, combined = (trial_anchors, trial)
                    anchor_ids.add(chunk_id)
                elif not already_included:
                    del selected[chunk_id]
        return (_render(combined), combined)

    def _combine(
        self, selected: dict[str, Chunk], anchors: list[SearchResult]
    ) -> list[SearchResult]:
        """把选中的原文片段按书籍阅读顺序合并，并维护来源的片段范围。"""
        groups: list[list[Chunk]] = []
        for chunk in sorted(selected.values(), key=_position):
            if groups and _adjacent(groups[-1][-1], chunk):
                groups[-1].append(chunk)
            else:
                groups.append([chunk])
        ranked = {anchor.chunk.chunk_id: (rank, anchor) for rank, anchor in enumerate(anchors)}
        passages: list[tuple[int, SearchResult]] = []
        for group in groups:
            rank, anchor = min(
                (ranked[chunk.chunk_id] for chunk in group if chunk.chunk_id in ranked)
            )
            if len(group) > 1:
                text = group[0].text
                for chunk in group[1:]:
                    text = _join_chunks(text, chunk.text, self.overlap)
                anchor = replace(
                    anchor,
                    chunk=replace(anchor.chunk, text=text),
                    context_ordinals=(group[0].ordinal, group[-1].ordinal),
                )
            passages.append((rank, anchor))
        return [result for _, result in sorted(passages, key=lambda passage: passage[0])]


def _join_chunks(left: str, right: str, overlap: int) -> str:
    """按已知重叠长度拼接相邻文本，去掉重复边界内容。"""
    limit = min(len(left), len(right), overlap)
    minimum = max(1, min(8, overlap))
    for length in range(limit, minimum - 1, -1):
        if left.endswith(right[:length]):
            return left + right[length:]
    return left + "\n" + right


def _render(results: list[SearchResult]) -> str:
    """把合并后的片段重新渲染为带连续引用编号的参考资料及来源列表。"""
    return "\n\n".join((_format_source(index, result) for index, result in enumerate(results, 1)))
