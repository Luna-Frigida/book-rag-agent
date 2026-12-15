"""书库导入、知识库问答和角色场景的交互入口。"""

from __future__ import annotations
import argparse
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from .config import Settings, load_settings
from .ingestion.library import LibraryIndexer
from .ingestion.loaders import resolve_book_files
from .llm.client import LLMClient
from .models import SearchResult
from .output import format_sources
from .progress import progress_scope, stage
from .rag.service import RAGService
from .retrieval.index_store import IndexStore
from .retrieval.scope import ChapterScope

if TYPE_CHECKING:
    from .agents.interactive import SceneConsole
    from .agents.store import CharacterProfile, SceneSession
CHAT_HELP = "/books 已入库书籍 · /ingest 导入或续建 · /reload 读取已入库索引\n/role 新建场景 · /scenes 恢复场景 · /profile 查看当前角色 · /qa 返回书籍问答\n/clear 清空问答历史 · /help 显示命令 · /exit 退出"


def _positive_int(raw: str) -> int:
    """argparse 类型转换器：只接受大于 0 的整数参数。"""
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("必须是大于 0 的整数")
    return value


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器，定义 ingest、ask、search、chat 和 books 子命令。"""
    parser = argparse.ArgumentParser(
        prog="python main.py", description="EPUB/TXT 书籍向量 RAG 助手；无参数运行即进入连续问答"
    )
    subparsers = parser.add_subparsers(dest="command")
    ingest = subparsers.add_parser("ingest", help="解析 EPUB/TXT 并建立/更新向量索引")
    ingest.add_argument("path", nargs="?", help="EPUB/TXT 文件或目录；不填则使用 data/books/")
    ask = subparsers.add_parser("ask", help="检索知识库并让 LLM 回答")
    ask.add_argument("question", help="你的问题")
    ask.add_argument("--top-k", type=_positive_int, default=None, help="检索片段数")
    ask.add_argument("--show-context", action="store_true", help="打印命中的原文")
    ask.add_argument("--no-sources", action="store_true", help="不打印来源列表")
    search = subparsers.add_parser("search", help="本地检索并重排，不生成回答")
    search.add_argument("question", help="检索关键词或问题")
    search.add_argument("--top-k", type=_positive_int, default=None, help="返回片段数")
    chat = subparsers.add_parser("chat", help="读取已入库书籍并进入交互，不自动导入")
    chat.add_argument("--top-k", type=_positive_int, default=None, help="检索片段数")
    subparsers.add_parser("books", help="列出索引中的书")
    return parser


def _print_sources(results: list[SearchResult], show_text: bool = False) -> None:
    """按排名打印检索来源及可选原文片段。"""
    if not results:
        return
    print("\n来源：\n" + format_sources(results, show_text))


def _run_ingest(settings: Settings, path_arg: str | None) -> int:
    """执行全库同步或指定单本书籍的导入，并在结束后加载检索服务。"""
    target = Path(path_arg).resolve() if path_arg else settings.books_dir
    if not resolve_book_files(target) and (
        path_arg or not IndexStore(settings.index_file).load().books
    ):
        print(f"没有找到 EPUB/TXT：{target}")
        print("先把书复制到 data/books/，或指定文件路径。")
        return 1
    with LibraryIndexer(settings) as library:
        library.sync(target if path_arg else None)
    print(f"索引文件：{settings.index_file}")
    print(f"Chroma 数据库：{settings.chroma_path}")
    return 0


def _run_search(settings: Settings, question: str, top_k: int | None) -> int:
    """只执行检索并打印命中片段，不调用聊天模型生成答案。"""
    with LibraryIndexer(settings) as library:
        retriever = library.load_retriever()
        if not len(retriever):
            print("知识库为空，请先执行 ingest。")
            return 1
        with stage("本轮检索", "关键词与向量混合召回，再本地重排"):
            results = retriever.search(question, top_k or settings.top_k)
    if not results:
        print("没有检索到相关内容。")
        return 0
    return 0


def _run_ask(
    settings: Settings, question: str, top_k: int | None, show_context: bool, no_sources: bool
) -> int:
    """执行一次 RAG 问答并按参数打印来源或上下文。"""
    with LibraryIndexer(settings) as library:
        service = RAGService.from_library(library, LLMClient(settings))
        answer = service.ask(question, top_k=top_k)
    if not no_sources:
        _print_sources(answer.sources, show_text=show_context)
    print("\n回答：")
    print(answer.text)
    return 0


def _run_chat(settings: Settings, top_k: int | None) -> int:
    """创建书库索引器并进入交互式问答与角色场景会话。"""
    settings.validate_llm()
    library = LibraryIndexer(settings)
    try:
        return _chat_session(settings, top_k, library)
    finally:
        library.close()


def _chat_session(settings: Settings, top_k: int | None, library: LibraryIndexer) -> int:
    """交互式主循环：处理内置命令、角色场景切换和普通书籍问答。"""
    llm = LLMClient(settings)
    print(f"书籍目录：{settings.books_dir}")
    service: RAGService | None = None
    history: list[dict[str, str]] = []
    scene_console: SceneConsole | None = None
    session: SceneSession | None = None

    def refresh() -> None:
        """重新加载书库索引并刷新当前 RAG 服务，失败时保留已有会话。"""
        nonlocal service
        try:
            with stage("书库读取", "加载已入库的片段和检索索引"):
                refreshed = RAGService.from_library(library, llm)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"书库读取失败：{exc}。可以输入 /reload 再试。")
            return
        service = refreshed
        if not len(service.retriever):
            print("知识库为空。把 EPUB/TXT 放进书籍目录，再输入 /ingest 选择导入。")

    def scene_search(
        profile: CharacterProfile, query: str, scope: ChapterScope
    ) -> list[SearchResult]:
        """在场景绑定的书籍版本和剧情上限内检索原文，供角色回复引用。"""
        if service is None:
            print("原文检索尚未就绪。本轮将使用已保存的人物档案。")
            return []
        if service.book_versions.get(profile.book_id) != profile.revision:
            print("此场景绑定的书籍版本不在当前检索索引中。本轮将使用已保存的人物档案。")
            return []
        return service.retrieve(query, top_k=6, scope=scope)

    refresh()
    print("已进入书籍问答。输入问题开始，或用下列命令切换：")
    print(CHAT_HELP)
    while True:
        try:
            prompt = f"\n你（与 {session.profile.name} 对话）> " if session else "\n你> "
            question = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not question:
            continue
        command, _, argument = question.partition(" ")
        command = command.lower()
        if command in {"/exit", "/quit"}:
            print("再见。")
            return 0
        if question.startswith("/"):
            try:
                if command == "/clear":
                    history.clear()
                    print("书籍问答历史已清空。")
                elif command == "/books":
                    _run_books(settings)
                elif command == "/reload":
                    refresh()
                elif command == "/ingest":
                    confirmed, target = _select_import(settings, argument)
                    if confirmed:
                        try:
                            with stage("书籍导入", "解析选定的书籍并补齐缺失向量"):
                                library.sync(target)
                        finally:
                            refresh()
                elif command in {"/role", "/scenes"}:
                    from .agents.interactive import SceneConsole

                    if scene_console is None:
                        scene_console = SceneConsole(
                            library.store,
                            settings.index_dir / "characters.sqlite3",
                            llm,
                            scene_search,
                        )
                    selected = (
                        scene_console.create() if command == "/role" else scene_console.resume()
                    )
                    if selected is not None:
                        session = selected
                        print(f"当前场景：{session.profile.name} · {session.profile.chapter_title}")
                        print(session.scene)
                elif command == "/qa":
                    session = None
                    print("已返回书籍问答。")
                elif command == "/profile":
                    from .agents.interactive import show_profile

                    if session is None:
                        print("用 /role 新建场景，或用 /scenes 恢复后再查看档案。")
                    else:
                        show_profile(session.profile)
                else:
                    print(CHAT_HELP)
            except (EOFError, KeyboardInterrupt):
                print(
                    "\n操作已取消。导入时已完成的向量批次可以继续使用。"
                    if command == "/ingest"
                    else "\n操作已取消。"
                )
            except (ImportError, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
                print(f"操作失败：{exc}")
            continue
        if session is not None and scene_console is not None:
            try:
                reply = scene_console.agent.reply(session, question)
                print(f"\n{session.profile.name}>\n{reply}")
            except KeyboardInterrupt:
                print("\n本轮角色对话已取消。")
            except (RuntimeError, ValueError, sqlite3.Error) as exc:
                print(f"本轮角色对话失败：{exc}。可以重试或继续输入。")
            continue
        if service is None:
            print("原文检索尚未就绪。输入 /reload 重读索引，或用 /ingest 导入与续建。")
            continue
        if not len(service.retriever):
            print("知识库为空，请先输入 /ingest 选择导入。")
            continue
        try:
            answer = service.ask(question, top_k=top_k, history=history)
        except (ValueError, RuntimeError) as exc:
            print(f"本次问答失败：{exc}。可以重试或继续输入其他问题。")
            continue
        print("\n助手>")
        print(answer.text)
        if answer.used_llm:
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer.text},
                ]
            )
            limit = settings.max_history_messages
            if limit:
                del history[:-limit]
            else:
                history.clear()


def _select_import(settings: Settings, argument: str) -> tuple[bool, Path | None]:
    """解析 /ingest 参数；无参数时列出可导入书籍并读取用户编号选择。"""
    if argument.strip().casefold() == "all":
        return (True, None)
    if argument.strip():
        return (True, Path(argument.strip().strip('"')).expanduser().resolve())
    files = resolve_book_files(settings.books_dir)
    if not files:
        if IndexStore(settings.index_file).load().books:
            print("书籍目录没有源文件。可输入 all 修复或迁移已有索引。")
        else:
            print(f"没有找到 EPUB/TXT。请先把书放到 {settings.books_dir}。")
            return (False, None)
    indexed_paths = {
        Path(book.source_path).resolve() for book in IndexStore(settings.index_file).load().books
    }
    root = settings.books_dir.resolve()
    for i, source in enumerate(files, 1):
        status = "已有入库记录" if source in indexed_paths else "待导入"
        display = source.relative_to(root) if source.is_relative_to(root) else source
        print(f"  {i}. [{status}] {display}")
    while True:
        raw = input("输入书籍编号导入，输入 all 全部同步，回车取消> ").strip()
        if not raw:
            return (False, None)
        if raw.casefold() == "all":
            return (True, None)
        if raw.isascii() and raw.isdecimal() and (len(raw) <= 9) and (1 <= int(raw) <= len(files)):
            return (True, files[int(raw) - 1])
        print("请输入列表中的编号、all，或回车取消。")


def _run_books(settings: Settings) -> int:
    """读取本地索引并列出已入库书籍的元数据和片段数量。"""
    index = IndexStore(settings.index_file).load()
    if not index.books:
        print("索引中还没有书。")
        return 0
    print("索引中的书：")
    for record in index.books:
        print(
            f"  - 《{record.title}》 / {record.author or '未知作者'} / {record.chapter_count} 章 / {record.chunk_count} 个片段"
        )
        print(f"    book_id={record.book_id}")
        print(f"    source={record.source_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """程序主入口：配置 UTF-8 输出并在进度上报上下文中分发命令。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
        settings.ensure_data_dirs()
        with progress_scope(lambda message: print(message, flush=True)):
            return _dispatch(settings, args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130


def _dispatch(settings: Settings, args: argparse.Namespace) -> int:
    """根据解析后的命令行参数选择对应的命令处理函数。"""
    if args.command is None:
        return _run_chat(settings, None)
    if args.command == "ingest":
        return _run_ingest(settings, args.path)
    if args.command == "ask":
        return _run_ask(settings, args.question, args.top_k, args.show_context, args.no_sources)
    if args.command == "search":
        return _run_search(settings, args.question, args.top_k)
    if args.command == "chat":
        return _run_chat(settings, args.top_k)
    if args.command == "books":
        return _run_books(settings)
    raise ValueError(f"未知命令：{args.command}")
