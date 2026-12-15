"""用 LangGraph 编排场景对话，SQLite 保存每轮提交后的状态。"""

from __future__ import annotations
import json
from collections.abc import Callable
from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError
from ..llm.client import LLMClient, LLMError
from ..models import SearchResult
from ..progress import report_messages, report_progress, stage
from ..prompts import SCENE_ROLE_REPLY_SYSTEM_PROMPT, SCENE_ROUTE_SYSTEM_PROMPT
from ..rag.service import build_context
from ..retrieval.scope import ChapterScope
from .profiles import model_json
from .store import CharacterProfile, CharacterStore, SceneSession

SceneSearch = Callable[[CharacterProfile, str, ChapterScope], list[SearchResult]]


class Route(BaseModel):
    """场景对话的意图路由结果：闲聊或检索原著。"""

    action: Literal["chat", "lookup"]
    query: str = Field(default="", max_length=240)


class SceneState(TypedDict, total=False):
    """LangGraph 场景对话在各节点之间传递的状态。"""

    session: SceneSession
    question: str
    turn_count: int
    history: list[dict[str, str]]
    route: Literal["chat", "lookup"]
    query: str
    evidence: str
    reply: str


class SceneAgent:
    """基于 LangGraph 的角色场景代理：加载历史、路由、按需查原文并持久化对话。"""

    def __init__(self, store: CharacterStore, llm: LLMClient, search: SceneSearch) -> None:
        """构建并编译角色对话图，注册加载、路由、查书、回复和保存节点。"""
        self.store = store
        self.llm = llm
        self.search = search
        graph = StateGraph(SceneState)
        graph.add_node("load_scene", self._load_scene)
        graph.add_node("route_turn", self._route_turn)
        graph.add_node("lookup_book", self._lookup_book)
        graph.add_node("role_reply", self._role_reply)
        graph.add_node("save_turn", self._save_turn)
        graph.add_edge(START, "load_scene")
        graph.add_edge("load_scene", "route_turn")
        graph.add_conditional_edges(
            "route_turn",
            lambda state: state["route"],
            {"chat": "role_reply", "lookup": "lookup_book"},
        )
        graph.add_edge("lookup_book", "role_reply")
        graph.add_edge("role_reply", "save_turn")
        graph.add_edge("save_turn", END)
        self.graph = graph.compile()

    def reply(self, session: SceneSession, question: str) -> str:
        """校验用户输入，执行场景对话图并返回角色回复。"""
        question = question.strip()
        if not 1 <= len(question) <= 2000:
            raise ValueError("角色对话每轮请输入 1 至 2000 字符。")
        return self.graph.invoke({"session": session, "question": question})["reply"]

    def _load_scene(self, state: SceneState) -> SceneState:
        """读取会话历史轮次和最近消息，供路由与回复节点使用。"""
        turn_count, history = self.store.history(state["session"].session_id)
        return {"turn_count": turn_count, "history": history}

    def _route_turn(self, state: SceneState) -> SceneState:
        """让模型判断本轮是否必须查询原著；判断失败时保守地选择查原文。"""
        profile = state["session"].profile
        data = {
            "角色": profile.name,
            "检索用别名": profile.aliases,
            "场景": state["session"].scene,
            "最近对话": state["history"][-4:],
            "本轮": state["question"],
        }
        messages = [
            {"role": "system", "content": SCENE_ROUTE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        with stage("场景路由", "判断本轮是否需要查原著") as status:
            try:
                route = Route.model_validate_json(
                    model_json(self.llm.chat(messages, temperature=0))
                )
            except (ValidationError, LLMError):
                route = Route(action="lookup")
            query = route.query.strip() or f"{profile.name} {state['question'][:240]}"
            status.result = f"查原文：{query}" if route.action == "lookup" else "场景对话"
        return {"route": route.action, "query": query, "evidence": ""}

    def _lookup_book(self, state: SceneState) -> SceneState:
        """仅在所选书籍和剧情上限内检索原文，并整理为角色可用证据。"""
        profile = state["session"].profile
        scope = ChapterScope(
            f"《{profile.book_title}》至 {profile.chapter_title}",
            book_ids=(profile.book_id,),
            max_chapter_index=profile.chapter_index,
        )
        hits = self.search(profile, state["query"], scope)
        evidence, _ = build_context([hit for hit in hits if scope.matches(hit.chunk)], 6000)
        if not evidence:
            report_progress("场景原文", "当前书籍和剧情范围没有可用证据")
        return {"evidence": evidence}

    def _role_reply(self, state: SceneState) -> SceneState:
        """组合人物档案、假想场景、原文证据与历史，生成符合角色口吻的回复。"""
        session = state["session"]
        profile = session.profile
        data = {
            "书籍": profile.book_title,
            "角色": profile.name,
            "剧情上限": profile.chapter_title,
            "人物档案": [
                item.model_dump(exclude={"chunk_id", "chapter_index"})
                for item in profile.observations
            ],
            "用户设定的假想场景": session.scene,
            "查原著": state["route"] == "lookup",
            "本轮找到的原文": state["evidence"],
            "此前假想场景对话": state["history"],
            "用户本轮发言": state["question"],
        }
        messages = [
            {"role": "system", "content": SCENE_ROLE_REPLY_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        with stage("角色回复", f"生成 {profile.name} 的回应") as status:
            report_messages(messages)
            reply = self.llm.chat(messages)
            status.result = f"{len(reply)} 字符"
        return {"reply": reply}

    def _save_turn(self, state: SceneState) -> SceneState:
        """通过乐观并发检查把本轮问答追加到会话历史。"""
        self.store.append_turn(
            state["session"].session_id, state["turn_count"], state["question"], state["reply"]
        )
        return {}
