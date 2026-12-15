"""轻量 BM25 检索器。"""

from __future__ import annotations
import math
import re
from collections import Counter
from heapq import nsmallest
from ..models import Chunk, SearchResult
from .base import Retriever
from .scope import ChapterScope

_WORD_PATTERN = re.compile("[A-Za-z0-9_]+")
_CJK_PATTERN = re.compile("[\\u3400-\\u4dbf\\u4e00-\\u9fff]+")


def tokenize(text: str) -> list[str]:
    """兼顾中英文的简化分词。"""
    tokens = [match.group(0).lower() for match in _WORD_PATTERN.finditer(text)]
    for sequence in _CJK_PATTERN.findall(text):
        tokens.extend(sequence)
        tokens.extend((sequence[i : i + 2] for i in range(len(sequence) - 1)))
    return tokens


class BM25Index(Retriever):
    """基于倒排索引的 BM25 关键词检索器，支持章节范围过滤。"""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        """统计词频、文档长度、平均长度、IDF 和长度归一化项，构建紧凑倒排表。"""
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        from array import array

        self._postings: dict[str, tuple[array, array]] = {}
        self._doc_lengths: list[int] = []
        for index, chunk in enumerate(self.chunks):
            freqs = Counter(tokenize(chunk.search_text))
            self._doc_lengths.append(sum(freqs.values()))
            for term, frequency in freqs.items():
                if term not in self._postings:
                    self._postings[term] = (array("I"), array("I"))
                ids, frequencies = self._postings[term]
                ids.append(index)
                frequencies.append(frequency)
        self._avg_length = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )
        number_of_docs = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (number_of_docs - len(ids) + 0.5) / (len(ids) + 0.5))
            for term, (ids, _) in self._postings.items()
        }
        self._norms = (
            [
                self.k1 * (1.0 - self.b + self.b * length / self._avg_length)
                for length in self._doc_lengths
            ]
            if self._avg_length
            else []
        )

    def search(
        self, query: str, top_k: int = 4, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """计算查询词命中片段的 BM25 分数，按分数和稳定顺序返回前 top_k 条。"""
        if top_k <= 0 or not self.chunks:
            return []
        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []
        scores: dict[int, float] = {}
        for term in query_terms:
            postings = self._postings.get(term)
            if postings is None:
                continue
            multiplier = self._idf[term] * (self.k1 + 1.0)
            for index, frequency in zip(*postings):
                scores[index] = scores.get(index, 0.0) + multiplier * frequency / (
                    frequency + self._norms[index]
                )
        eligible = scores if scope is None else (i for i in scores if scope.matches(self.chunks[i]))
        best = nsmallest(
            top_k, eligible, key=lambda index: (-scores[index], self.chunks[index].ordinal, index)
        )
        return [
            SearchResult(
                self.chunks[index], scores[index], score_method="bm25", keyword_score=scores[index]
            )
            for index in best
        ]

    def __len__(self) -> int:
        """返回索引中的片段总数。"""
        return len(self.chunks)
