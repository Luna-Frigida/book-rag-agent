"""从选定剧情范围的原文提取带证据的人物档案。"""

from __future__ import annotations
import hashlib
import json
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from itertools import chain
from pydantic import BaseModel, Field
from ..llm.client import LLMClient
from ..models import BookRecord, Chunk
from ..progress import stage
from ..prompts import PROFILE_EXTRACTION_SYSTEM_PROMPT
from .store import CharacterProfile, CharacterStore, Observation


class Reading(BaseModel):
    """模型提取的一条带原文引用的角色观察草稿。"""

    source: int
    aspect: str
    detail: str
    quote: str


class ProfileDraft(BaseModel):
    """人物档案提取模型返回的观察列表结构。"""

    observations: list[Reading] = Field(max_length=8)


def model_json(raw: str) -> str:
    """去掉模型输出中可选的 Markdown 代码围栏，返回 JSON 文本。"""
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        return raw.partition("\n")[2].removesuffix("```").strip()
    return raw


def _normalized(text: str) -> str:
    """对角色名和原文做 NFKC 规范化、去首尾空白并转小写以便匹配。"""
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _sample_evidence(
    chunks: list[Chunk], names: tuple[str, ...], chapter_index: int
) -> list[Chunk]:
    """在剧情上限内按章节均衡选取包含角色名的原文片段作为提取证据。"""
    by_chapter: dict[int, list[Chunk]] = defaultdict(list)
    for chunk in sorted(chunks, key=lambda item: (item.chapter_index, item.ordinal)):
        text = _normalized(chunk.text)
        if any((name in text for name in names)):
            by_chapter[chunk.chapter_index].append(chunk)
    if not by_chapter:
        raise ValueError(
            "这一剧情范围没有找到该角色的名字。可以尝试输入原文中的别名或选择其他章节。"
        )

    def richness(chunk: Chunk) -> int:
        """计算片段中角色名出现次数和对话密度，用于同章证据优先排序。"""
        text = _normalized(chunk.text)
        return sum((text.count(name) for name in names)) + min(chunk.text.count("“"), 4)

    chapters = list(by_chapter)
    if len(chapters) > 10:
        chapters = [chapters[i * (len(chapters) - 1) // 9] for i in range(10)]
    ranked = [sorted(by_chapter[chapter], key=richness, reverse=True) for chapter in chapters]
    best = [items[0] for items in ranked]
    remaining = list(chain.from_iterable((items[1:] for items in reversed(ranked))))
    selected = (best + remaining)[:12]
    selected.sort(
        key=lambda item: (item.chapter_index != chapter_index, item.chapter_index, item.ordinal)
    )
    return selected


def load_profile(
    store: CharacterStore,
    llm: LLMClient,
    book: BookRecord,
    chunks: Iterable[Chunk],
    chapter_index: int,
    name: str,
    aliases: tuple[str, ...] = (),
) -> CharacterProfile:
    """为指定书籍、章节上限和角色名生成或加载可缓存的角色档案。"""
    name = name.strip()
    names = tuple(
        dict.fromkeys((_normalized(value) for value in (name, *aliases) if value.strip()))
    )
    if not name or len(aliases) > 5 or any((len(value) > 60 for value in (name, *aliases))):
        raise ValueError("请输入角色名，最多附带 5 个别名，每个名称不超过 60 字符。")
    key = json.dumps(
        [book.book_id, book.pipeline_signature, chapter_index, names], ensure_ascii=False
    )
    profile_id = hashlib.sha256(key.encode()).hexdigest()
    if profile := store.get_profile(profile_id):
        return profile
    eligible = [
        chunk
        for chunk in chunks
        if chunk.book_id == book.book_id and chunk.chapter_index <= chapter_index
    ]
    boundary = next((chunk for chunk in eligible if chunk.chapter_index == chapter_index), None)
    if boundary is None:
        raise ValueError("所选章节不在已入库的书中。")
    with stage("人物档案", f"从《{book.title}》的已读原文提取 {name} 的人物特点") as status:
        evidence = _sample_evidence(eligible, names, chapter_index)
        payload = {
            "角色": name,
            "用于查找的别名": aliases,
            "剧情上限": boundary.chapter_title,
            "原文": [
                {"source": i, "章节": chunk.chapter_title, "正文": chunk.text}
                for i, chunk in enumerate(evidence, 1)
            ],
        }
        messages = [
            {"role": "system", "content": PROFILE_EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        draft = ProfileDraft.model_validate_json(model_json(llm.chat(messages, temperature=0)))
        observations = []
        seen: set[tuple[str, str]] = set()
        for item in draft.observations:
            if not 1 <= item.source <= len(evidence):
                continue
            chunk = evidence[item.source - 1]
            quote, detail, aspect = (item.quote.strip(), item.detail.strip(), item.aspect.strip())
            key = (chunk.chunk_id, quote)
            if (
                key in seen
                or not 4 <= len(quote) <= 160
                or quote not in chunk.text
                or (not 1 <= len(aspect) <= 30)
                or (not 1 <= len(detail) <= 240)
            ):
                continue
            seen.add(key)
            observations.append(
                Observation(
                    aspect=aspect,
                    detail=detail,
                    quote=quote,
                    chunk_id=chunk.chunk_id,
                    chapter_index=chunk.chapter_index,
                    chapter_title=chunk.chapter_title,
                )
            )
        if not observations:
            raise ValueError(
                "没有提取到带可核对原文的人物特点。可重试，或换一个角色出场较多的章节。"
            )
        status.result = f"保留 {len(observations)} 条带原文摘录的观察"
        return store.save_profile(
            CharacterProfile(
                profile_id=profile_id,
                book_id=book.book_id,
                book_title=book.title,
                revision=book.pipeline_signature,
                chapter_index=chapter_index,
                chapter_title=boundary.chapter_title,
                name=name,
                aliases=[alias for alias in aliases if alias],
                observations=observations,
            )
        )
