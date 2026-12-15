"""可选的阶段提示；CLI 启用，模型和检索接口保持与显示方式无关。"""

from __future__ import annotations
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from .models import SearchResult
from .output import format_messages, format_sources

_reporter: ContextVar[Callable[[str], None] | None] = ContextVar("rag_reporter", default=None)


def report_progress(label: str, message: str) -> None:
    """向当前上下文绑定的上报器发送一条带阶段标签的进度消息。"""
    reporter = _reporter.get()
    if reporter is not None:
        reporter(f"【{label}】{message}")


def report_warning(label: str, message: str) -> None:
    """命令行显示警告，未安装进度回调的库调用也能看到降级原因。"""
    if _reporter.get() is None:
        logging.getLogger(__name__).warning("【%s】%s", label, message)
    else:
        report_progress(label, message)


def report_sources(label: str, results: list[SearchResult]) -> None:
    """在已启用进度上报时，输出完整来源列表供调试和审核。"""
    if _reporter.get() is not None:
        report_progress(
            label,
            f"共 {len(results)} 个片段（按排名顺序，全文如下）：\n{format_sources(results, show_text=True)}",
        )


def report_messages(messages: list[dict[str, str]]) -> None:
    """在已启用进度上报时，输出实际发送给 LLM 的完整消息内容。"""
    if _reporter.get() is not None:
        report_progress(
            "LLM 请求内容",
            "以下为实际发送的完整消息，按发送顺序排列：\n" + format_messages(messages),
        )


@contextmanager
def progress_scope(reporter: Callable[[str], None]) -> Iterator[None]:
    """在上下文管理器范围内绑定进度上报器，退出时恢复原值。"""
    token = _reporter.set(reporter)
    try:
        yield
    finally:
        _reporter.reset(token)


@dataclass
class Stage:
    """阶段状态对象，供处理节点填写简短结果摘要。"""

    result: str = ""


@contextmanager
def stage(label: str, message: str, *, announce_start: bool = True) -> Iterator[Stage]:
    """计时并上报一个处理阶段的开始、成功结果或失败/中断。"""
    state = Stage()
    if announce_start:
        report_progress(label, f"开始：{message}")
    started = perf_counter()
    try:
        yield state
    except BaseException:
        report_progress(label, f"失败或中断（{perf_counter() - started:.2f} 秒）")
        raise
    else:
        detail = f"：{state.result}" if state.result else ""
        report_progress(label, f"完成{detail}（{perf_counter() - started:.2f} 秒）")
