"""离线对比基线模式与增强模式的问答效果；运行时会调用真实模型和本地书库，
读取 eval 用例并输出各阶段的耗时、证据召回和引用检查结果。"""

from __future__ import annotations
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load_settings
from app.ingestion.library import LibraryIndexer
from app.llm.client import LLMClient
from app.models import SearchResult
from app.progress import progress_scope
from app.rag.grounding import citation_problem
from app.rag.service import RAGService
from app.retrieval.base import Retriever
from app.retrieval.scope import ChapterScope


class ObservedRetriever:
    """代理底层检索器并记录最后一次命中的测试包装器。"""

    def __init__(self, retriever: Retriever) -> None:
        """保存被代理的检索器并初始化命中记录。"""
        self.retriever = retriever
        self.last_hits: list[SearchResult] = []

    def __len__(self) -> int:
        """透传底层检索器的片段数量。"""
        return len(self.retriever)

    def search(
        self, query: str, top_k: int = 4, *, scope: ChapterScope | None = None
    ) -> list[SearchResult]:
        """调用底层检索器，缓存并返回最近一次检索结果。"""
        options = {"scope": scope} if scope is not None else {}
        self.last_hits = self.retriever.search(query, top_k, **options)
        return self.last_hits


def has_evidence(results: list[SearchResult], case: dict) -> bool | None:
    """检查检索结果中指定章节的原文是否覆盖用例要求的全部证据词。"""
    if not case["chapter_titles"]:
        return None
    text = "\n".join(
        (
            result.chunk.text
            for result in results
            if result.chunk.chapter_title in case["chapter_titles"]
        )
    )
    return bool(text) and all((term in text for term in case["evidence_terms"]))


def evaluate(service: RAGService, retriever: ObservedRetriever, case: dict) -> dict:
    """执行单个评测用例，收集耗时、命中、证据、引用和回答等指标。"""
    retriever.last_hits = []
    timings: dict[str, float] = {}

    def record_timing(message: str) -> None:
        """从阶段进度文本中解析各阶段耗时，汇总到本次评测结果。"""
        if message.startswith("【重排警告】"):
            print(message, file=sys.stderr, flush=True)
        first_line = message.split("\n", 1)[0]
        prefix, _, rest = first_line.partition("】")
        if rest.startswith("完成") and rest.endswith(" 秒）") and ("（" in rest):
            timings[prefix.lstrip("【")] = float(rest.rsplit("（", 1)[-1].split(" ", 1)[0])

    start = perf_counter()
    with progress_scope(record_timing):
        answer = service.ask(case["question"], history=case.get("history"))
    reranked = [hit for hit in retriever.last_hits if hit.retrieval_score is not None]
    expected_chapters = case["chapter_titles"]
    term_match = None
    if case["answer_terms"]:
        term_match = all(
            (any((term in answer.text for term in group)) for group in case["answer_terms"])
        )
    return {
        "id": case["id"],
        "seconds": round(perf_counter() - start, 2),
        "stage_seconds": timings,
        "retrieved": len(retriever.last_hits),
        "evidence_in_retrieved": has_evidence(retriever.last_hits, case),
        "reranked": len(reranked),
        "evidence_in_reranked": has_evidence(reranked, case) if reranked else None,
        "evidence_in_prompt": has_evidence(answer.sources, case),
        "context_chapters": list(
            dict.fromkeys((hit.chunk.chapter_title for hit in answer.sources))
        ),
        "out_of_scope_sources": (
            sum((hit.chunk.chapter_title not in expected_chapters for hit in answer.sources))
            if expected_chapters and "history" not in case
            else None
        ),
        "skipped_generation": not answer.used_llm,
        "answer_terms_matched": term_match,
        "citation_numbers_valid": (
            citation_problem(answer.text, len(answer.sources)) is None if answer.used_llm else None
        ),
        "answer": answer.text,
    }


def main() -> None:
    """离线评测入口：读取 JSON 用例，分别运行基线与增强模式并输出对比报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("novelqa.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=["baseline", "enhanced", "both"], default="both")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    settings = replace(load_settings(), llm_temperature=0)
    llm = LLMClient(settings)
    report = {}
    for mode in ("baseline", "enhanced") if args.mode == "both" else (args.mode,):
        rows = []
        with LibraryIndexer(replace(settings, quality_mode=mode)) as library:
            service = RAGService.from_library(library, llm)
            observed = ObservedRetriever(service.retriever)
            service.retriever = observed
            for case in cases:
                row = evaluate(service, observed, case)
                rows.append(row)
                print(f"{mode} {case['id']}: {row['seconds']:.2f}s", file=sys.stderr, flush=True)
            report[mode] = {
                "evidence_in_retrieved": sum(row["evidence_in_retrieved"] is True for row in rows),
                "evidence_in_reranked": sum((row["evidence_in_reranked"] is True for row in rows)),
                "evidence_in_prompt": sum((row["evidence_in_prompt"] is True for row in rows)),
                "evidence_cases": sum((row["evidence_in_prompt"] is not None for row in rows)),
                "median_seconds": median((row["seconds"] for row in rows)),
                "cases": rows,
            }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
