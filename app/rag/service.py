"""RAG 编排层：检索 -> 构造上下文 -> 调用 LLM。

这一层只依赖 Retriever 协议和 LLMClient，以后可以把
RAGService.ask 直接包装成 Agent 的一个 Tool。
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from ..config import Settings
from ..llm.client import LLMClient, LLMError
from ..models import SearchResult
from ..prompts import (
    RAG_SYSTEM_PROMPT as SYSTEM_PROMPT,
    build_citation_retry_prompt,
    build_rag_system_prompt,
    build_rag_user_prompt,
)
from ..progress import report_messages, report_progress, stage
from ..retrieval.base import Retriever
from ..retrieval.scope import ChapterScope
from .grounding import citation_problem, is_follow_up, rewrite_follow_up

if TYPE_CHECKING:
    from ..ingestion.library import LibraryIndexer
    from .llama_context import LlamaIndexContext


@dataclass(frozen=True)
class RagAnswer:
    """一次 RAG 问答的结果：回答文本、实际引用来源和是否调用了 LLM。"""

    text: str
    sources: list[SearchResult]
    used_llm: bool


def _format_source(number: int, result: SearchResult) -> str:
    """把单个检索结果格式化为带书名、章节、位置和正文的引用资料块。"""
    chunk = result.chunk
    span = result.context_ordinals
    location = f"片段范围：{span[0] + 1}–{span[1] + 1}\n" if span else ""
    return f"[资料 {number}]\n书名：{chunk.book_title}\n章节：{chunk.chapter_title}\n{location}内容：\n{chunk.text}"


def build_context(results: list[SearchResult], max_chars: int) -> tuple[str, list[SearchResult]]:
    """拼接参考资料，并返回实际放入了 prompt 的来源。"""
    blocks: list[str] = []
    used: list[SearchResult] = []
    current_length = 0
    for result in results:
        block = _format_source(len(used) + 1, result)
        separator = "\n\n" if blocks else ""
        if used and current_length + len(separator) + len(block) > max_chars:
            break
        if not used and len(block) > max_chars:
            heading = len(block) - len(result.chunk.text)
            if heading >= max_chars:
                break
            result = replace(
                result, chunk=replace(result.chunk, text=result.chunk.text[: max_chars - heading])
            )
            block = _format_source(1, result)
        blocks.append(block)
        used.append(result)
        current_length += len(separator) + len(block)
    return ("\n\n".join(blocks), used)


class RAGService:
    """RAG 服务编排器：检索、上下文扩展、构建提示词、调用 LLM 并检查引用。"""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        llm: LLMClient | None = None,
        context_builder: LlamaIndexContext | None = None,
    ) -> None:
        """保存配置、检索器、可选 LLM 客户端和可选上下文构建器。"""
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.context_builder = context_builder
        self.book_versions: dict[str, str] = {}

    @classmethod
    def from_library(cls, library: LibraryIndexer, llm: LLMClient | None = None) -> RAGService:
        """从书库索引器加载检索器与同章上下文关系并构造服务。"""
        index = library.store.load()
        retriever = library.load_retriever(index)
        settings = library.settings
        context_builder = None
        if settings.context_mode == "llamaindex" and index.chunks:
            from .llama_context import LlamaIndexContext

            with stage("LlamaIndex", "准备同章片段的前后关系") as state:
                context_builder = LlamaIndexContext(index.chunks, settings.chunk_overlap)
                state.result = f"已关联 {len(index.chunks)} 个现有片段"
        service = cls(settings, retriever, llm, context_builder)
        service.book_versions = {book.book_id: book.pipeline_signature for book in index.books}
        return service

    @classmethod
    def from_settings(cls, settings: Settings, require_llm: bool = True) -> "RAGService":
        """根据配置直接创建书库索引器、可选 LLM 客户端和 RAG 服务。"""
        from ..ingestion.library import LibraryIndexer

        llm = LLMClient(settings) if require_llm else None
        return cls.from_library(LibraryIndexer(settings), llm)

    def retrieve(
        self, question: str, top_k: int | None = None, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """校验问题后按 top_k 和可选章节范围执行检索。"""
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空。")
        options = {"scope": scope} if scope is not None else {}
        return self.retriever.search(question, top_k or self.settings.top_k, **options)

    def ask(
        self, question: str, top_k: int | None = None, history: list[dict[str, str]] | None = None
    ) -> RagAnswer:
        """在阶段计时上下文中执行一次完整问答。"""
        with stage("本轮问答", "混合检索 → 本地重排 → 整理资料 → LLM 回答"):
            return self._ask(question, top_k, history)

    def _ask(
        self, question: str, top_k: int | None, history: list[dict[str, str]] | None
    ) -> RagAnswer:
        """问答主流程：处理历史与追问、检索、整理资料、调用模型并在增强模式检查引用。"""
        if not question.strip():
            raise ValueError("问题不能为空。")
        if len(self.retriever) == 0:
            report_progress("跳过回答", "知识库为空，未调用 LLM")
            return RagAnswer(
                text="知识库还是空的。请把 EPUB/TXT 书籍放进 data/books/，再运行 main.py 并输入 /ingest。",
                sources=[],
                used_llm=False,
            )
        question = question.strip()
        enhanced = self.settings.quality_mode == "enhanced"
        limit = self.settings.max_history_messages
        recent = [
            item
            for item in history or []
            if item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
            and item["content"]
        ]
        recent = recent[-limit:] if limit else []
        retrieval_question = question
        if enhanced and self.llm is not None and recent and is_follow_up(question):
            with stage("整理追问", "解析对话中的人物和事件指代") as state:
                retrieval_question = rewrite_follow_up(self.llm, question, recent)
                state.result = retrieval_question
        results = self.retrieve(retrieval_question, top_k=top_k)
        if not results:
            report_progress("跳过回答", "没有召回可用片段，未调用 LLM")
            return RagAnswer(
                text="书中没有找到与这个问题足够相关的内容。可以换一种问法再试试。",
                sources=[],
                used_llm=False,
            )
        if self.llm is None:
            raise RuntimeError("RAGService 未配置 LLMClient，不能生成回答。")
        context_method = "LlamaIndex 补入同章前后文" if self.context_builder else "使用重排原文"
        with stage("整理资料", f"{context_method}，按引用编号交给 LLM") as state:
            if self.context_builder is None:
                context, used_results = build_context(results, self.settings.max_context_chars)
            else:
                context, used_results = self.context_builder.build(
                    results, self.settings.max_context_chars, reserve_neighbors=enhanced
                )
            state.result = f"{len(used_results)} 个片段，参考资料共 {len(context)} 字符"
        if not used_results:
            return RagAnswer("参考资料预算过小，无法放入正文。", [], False)
        messages = [{"role": "system", "content": build_rag_system_prompt(enhanced)}]
        if retrieval_question == question:
            messages.extend(({"role": item["role"], "content": item["content"]} for item in recent))
        else:
            question += f"\n根据本轮上下文理解的追问：{retrieval_question}"
        messages.append({"role": "user", "content": build_rag_user_prompt(question, context)})
        with stage(
            "LLM 回答", f"调用 {self.settings.llm_model_id}，基于原文生成带引用的回答"
        ) as state:
            report_messages(messages)
            answer = self.llm.chat(messages)
            state.result = f"回答已生成，共 {len(answer)} 字符"
        if enhanced:
            answer = self._check_citations(answer, messages, len(used_results))
        return RagAnswer(text=answer, sources=used_results, used_llm=True)

    def _check_citations(
        self, answer: str, messages: list[dict[str, str]], source_count: int
    ) -> str:
        """检查回答引用；不合格时用同一资料重试一次，仍失败则原样标注问题。"""
        problem = citation_problem(answer, source_count)
        if problem is None:
            return answer
        with stage("检查引用", f"{problem}，用同一份原文再生成一次") as state:
            retry = [
                *messages[:-1],
                {
                    "role": "user",
                    "content": build_citation_retry_prompt(messages[-1]["content"], problem),
                },
            ]
            report_messages(retry)
            try:
                repaired = self.llm.chat(retry, temperature=0)
                problem = citation_problem(repaired, source_count)
                if problem is None:
                    state.result = "引用编号检查通过"
                    return repaired
            except LLMError:
                problem = "引用重试请求失败"
            state.result = problem
        return f"【引用检查未通过（{problem}）】\n{answer}"
