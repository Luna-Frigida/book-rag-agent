"""角色档案与场景会话的 SQLite 持久化。"""

from __future__ import annotations
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from pydantic import BaseModel, Field


class Observation(BaseModel):
    """角色档案中的单条观察，包含类别、描述和可验证的原文引用。"""

    aspect: str = Field(min_length=1, max_length=30)
    detail: str = Field(min_length=1, max_length=240)
    quote: str = Field(min_length=4, max_length=160)
    chunk_id: str
    chapter_index: int = Field(ge=0)
    chapter_title: str


class CharacterProfile(BaseModel):
    """可复用的角色档案快照，绑定书籍版本与剧情上限。"""

    profile_id: str
    book_id: str
    revision: str
    book_title: str
    chapter_index: int
    chapter_title: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    observations: list[Observation]


@dataclass(frozen=True)
class SceneSession:
    """一个已创建的角色场景会话及其角色档案和场景设定。"""

    session_id: str
    profile: CharacterProfile
    scene: str


class CharacterStore:
    """用 SQLite 持久化角色档案、场景会话和对话轮次。"""

    def __init__(self, path: Path) -> None:
        """创建数据库表结构并保存数据库文件路径。"""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(
                "\n                CREATE TABLE IF NOT EXISTS profiles (\n                    profile_id TEXT PRIMARY KEY,\n                    payload TEXT NOT NULL\n                );\n                CREATE TABLE IF NOT EXISTS sessions (\n                    session_id TEXT PRIMARY KEY,\n                    profile_id TEXT NOT NULL REFERENCES profiles(profile_id),\n                    scene TEXT NOT NULL,\n                    updated_at INTEGER NOT NULL DEFAULT (unixepoch()),\n                    turn_count INTEGER NOT NULL DEFAULT 0\n                );\n                CREATE TABLE IF NOT EXISTS turns (\n                    session_id TEXT NOT NULL REFERENCES sessions(session_id),\n                    turn_number INTEGER NOT NULL,\n                    user_text TEXT NOT NULL,\n                    reply TEXT NOT NULL,\n                    PRIMARY KEY (session_id, turn_number)\n                );\n            "
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """打开 SQLite 连接，启用外键、行工厂和事务提交/回滚上下文。"""
        db = sqlite3.connect(self.path, timeout=5)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def get_profile(self, profile_id: str) -> CharacterProfile | None:
        """按档案 ID 读取并反序列化角色档案，不存在时返回 None。"""
        with self._connect() as db:
            row = db.execute(
                "SELECT payload FROM profiles WHERE profile_id = ?", (profile_id,)
            ).fetchone()
        return CharacterProfile.model_validate_json(row["payload"]) if row else None

    def save_profile(self, profile: CharacterProfile) -> CharacterProfile:
        """幂等写入角色档案并返回数据库中实际保存的版本。"""
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO profiles VALUES (?, ?)",
                (profile.profile_id, profile.model_dump_json()),
            )
            row = db.execute(
                "SELECT payload FROM profiles WHERE profile_id = ?", (profile.profile_id,)
            ).fetchone()
        return CharacterProfile.model_validate_json(row["payload"])

    def create_session(self, profile: CharacterProfile, scene: str) -> SceneSession:
        """为角色档案创建带随机 ID 的新场景会话。"""
        session_id = uuid4().hex
        with self._connect() as db:
            db.execute(
                "INSERT INTO sessions (session_id, profile_id, scene) VALUES (?, ?, ?)",
                (session_id, profile.profile_id, scene),
            )
        return SceneSession(session_id, profile, scene)

    def sessions(self) -> list[SceneSession]:
        """按最近更新时间倒序列出所有已保存的场景会话。"""
        with self._connect() as db:
            rows = db.execute(
                "\n                SELECT sessions.session_id, sessions.scene, profiles.payload\n                FROM sessions JOIN profiles USING (profile_id)\n                ORDER BY sessions.updated_at DESC, sessions.rowid DESC\n            "
            ).fetchall()
        return [
            SceneSession(
                row["session_id"],
                CharacterProfile.model_validate_json(row["payload"]),
                row["scene"],
            )
            for row in rows
        ]

    def history(self, session_id: str, limit: int = 8) -> tuple[int, list[dict[str, str]]]:
        """在同一事务快照中读取会话轮次数和最近若干轮对话。"""
        with self._connect() as db:
            db.execute("BEGIN")
            session = db.execute(
                "SELECT turn_count FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if session is None:
                raise ValueError("找不到这个角色会话。")
            rows = db.execute(
                "\n                SELECT user_text, reply FROM turns WHERE session_id = ?\n                ORDER BY turn_number DESC LIMIT ?\n            ",
                (session_id, limit),
            ).fetchall()
        recent = []
        for row in reversed(rows):
            recent.append({"role": "user", "content": row["user_text"][:1500]})
            recent.append({"role": "assistant", "content": row["reply"][:1500]})
        return (session["turn_count"], recent)

    def append_turn(self, session_id: str, expected_turns: int, question: str, reply: str) -> None:
        """以乐观并发方式追加一轮对话，防止多窗口互相覆盖历史。"""
        with self._connect() as db:
            updated = db.execute(
                "\n                UPDATE sessions SET turn_count = turn_count + 1, updated_at = unixepoch()\n                WHERE session_id = ? AND turn_count = ?\n            ",
                (session_id, expected_turns),
            )
            if updated.rowcount != 1:
                raise RuntimeError("会话已在另一个窗口更新，请重试本轮。")
            db.execute(
                "INSERT INTO turns VALUES (?, ?, ?, ?)",
                (session_id, expected_turns + 1, question, reply),
            )
