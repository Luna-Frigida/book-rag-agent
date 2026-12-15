"""交互式选择书籍、章节、角色与已保存的场景。"""

from __future__ import annotations
from pathlib import Path
from ..llm.client import LLMClient
from ..models import Chunk
from ..retrieval.index_store import IndexStore
from ..retrieval.scope import ChapterScopeIndex
from .profiles import load_profile
from .scene_graph import SceneAgent, SceneSearch
from .store import CharacterProfile, CharacterStore, SceneSession


def choose(prompt: str, count: int) -> int | None:
    """显示编号列表并读取用户选择；直接回车返回 None。"""
    while True:
        raw = input(prompt).strip()
        if not raw:
            return None
        if raw.isascii() and raw.isdecimal() and (len(raw) <= 9) and (1 <= int(raw) <= count):
            return int(raw) - 1
        print(f"请输入 1 至 {count}，或直接回车取消。")


def _choose_chapter(chunks: list[Chunk]) -> int | None:
    """让用户按标题或阅读序号选择剧情上限章节，返回章节目录索引。"""
    chapters = {chunk.chapter_index: chunk.chapter_title for chunk in chunks}
    if not chapters:
        raise ValueError("这本书没有已入库的章节。")
    ordered = sorted(chapters)
    print(f"共 {len(ordered)} 个章节。开头的章节（# 后是书内阅读顺序）如下。")
    for i in ordered[:4]:
        print(f"  #{i + 1}  {chapters[i]}")
    scopes = ChapterScopeIndex(chunks)
    while True:
        raw = input("剧情上限（含该章，例如 第1章 / 序章 / #2，回车取消）> ").strip()
        if not raw:
            return None
        if raw.startswith("#") and raw[1:].isascii() and raw[1:].isdecimal() and (len(raw) <= 10):
            chapter_index = int(raw[1:]) - 1
            matches = [chapter_index] if chapter_index in chapters else []
        else:
            matches = [i for i, title in chapters.items() if title.casefold() == raw.casefold()]
            if not matches and (scope := scopes.resolve(raw)) is not None:
                matches = [
                    i for i, title in chapters.items() if title in (scope.chapter_titles or ())
                ]
        if len(matches) == 1:
            print(f"剧情上限：{chapters[matches[0]]}")
            return matches[0]
        if matches:
            print(
                "匹配到多个章节：" + "、".join((f"#{i + 1} {chapters[i]}" for i in sorted(matches)))
            )
        else:
            print("没有找到该章节，请检查标题或输入 #阅读顺序。")


class SceneConsole:
    """角色场景的交互式创建、恢复与开场控制台。"""

    def __init__(
        self, index: IndexStore, database: Path, llm: LLMClient, search: SceneSearch
    ) -> None:
        """初始化角色档案存储、场景代理和用户交互所需依赖。"""
        self.index = index
        self.store = CharacterStore(database)
        self.llm = llm
        self.agent = SceneAgent(self.store, llm, search)

    def create(self) -> SceneSession | None:
        """引导用户选择书籍、章节上限、角色名和假想场景并新建会话。"""
        index = self.index.load()
        books = sorted(index.books, key=lambda book: (book.title, book.book_id))
        if not books:
            print("请先用 /ingest 导入至少一本书。")
            return None
        for i, book in enumerate(books, 1):
            print(
                f"  {i}. 《{book.title}》 / {book.author or '未知作者'} / {Path(book.source_path).name}"
            )
        choice = choose("选择书籍（回车取消）> ", len(books))
        if choice is None:
            return None
        book = books[choice]
        chunks = [chunk for chunk in index.chunks if chunk.book_id == book.book_id]
        chapter = _choose_chapter(chunks)
        if chapter is None:
            return None
        name = input("角色名（可用逗号分隔别名，回车取消）> ").strip()
        if not name:
            return None
        name, *aliases = (item.strip() for item in name.replace("，", ",").split(","))
        scene = input("设定相遇场景（回车使用：你与角色初次见面）> ").strip()
        if len(scene) > 500:
            raise ValueError("场景设定最多 500 字符。")
        profile = load_profile(self.store, self.llm, book, chunks, chapter, name, tuple(aliases))
        return self.store.create_session(profile, scene or "你与角色初次见面，准备聊几句。")

    def resume(self) -> SceneSession | None:
        """列出已持久化的角色场景，恢复用户选中的会话。"""
        sessions = self.store.sessions()
        if not sessions:
            print("还没有保存的场景，输入 /role 新建。")
            return None
        for i, item in enumerate(sessions, 1):
            profile = item.profile
            scene = " ".join(item.scene.split())[:55]
            print(
                f"  {i}. {profile.name} / 《{profile.book_title}》 / {profile.chapter_title} / {scene}"
            )
        choice = choose("恢复场景（回车取消）> ", len(sessions))
        return sessions[choice] if choice is not None else None


def show_profile(profile: CharacterProfile) -> None:
    """在终端展示角色档案及其可追溯的原文证据。"""
    print(f"{profile.name} · 《{profile.book_title}》 · 截至 {profile.chapter_title}")
    for item in profile.observations:
        print(f"  {item.aspect} / {item.detail}")
        print(f"    {item.chapter_title} [{item.chunk_id}] 「{item.quote}」")
