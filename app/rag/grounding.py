"""问答证据约束：识别并改写追问，检查模型回答中的引用编号是否有效。"""

from __future__ import annotations
import json
import re
from ..llm.client import LLMClient, LLMError
from ..prompts import FOLLOWUP_REWRITE_SYSTEM_PROMPT

_FOLLOW_UP = re.compile(
    "^(?:那(?:么|后来)?|所以|接着|然后|后来|之后)?[，, ]*(?:他[们俩]?|她[们俩]?|它[们]?|这(?:件事|个|人|次|两人|两件事)|那(?:件事|个|人|次)|(?:后来|之后|然后|接着|之前)呢|(?:为什么|怎么|结果|原因)呢|为什么会这样)"
)
_CITATION = re.compile("\\[(\\d{1,6})\\]")
_ABSTENTION = "书中没有找到足够的信息"


def is_follow_up(question: str) -> bool:
    """根据长度和指代句式判断问题是否可能是需要结合历史的追问。"""
    return len(question) <= 180 and _FOLLOW_UP.match(question) is not None


def rewrite_follow_up(llm: LLMClient, question: str, history: list[dict[str, str]]) -> str:
    """仅用最近对话解析指代，把追问改写成可独立检索的问题；结果不可用时保留原问题。"""
    recent = [{"role": item["role"], "content": item["content"][-900:]} for item in history[-4:]]
    messages = [
        {"role": "system", "content": FOLLOWUP_REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps({"history": recent, "question": question}, ensure_ascii=False),
        },
    ]
    try:
        raw = llm.chat(messages, temperature=0).strip()
        if raw.startswith("```") and raw.endswith("```"):
            raw = raw.partition("\n")[2].removesuffix("```").strip()
        payload = json.loads(raw)
        rewritten = payload.get("question") if isinstance(payload, dict) else None
    except (LLMError, ValueError):
        return question
    if isinstance(rewritten, str):
        rewritten = rewritten.strip()
        if 4 <= len(rewritten) <= 240 and "\n" not in rewritten and (not is_follow_up(rewritten)):
            return rewritten
    return question


def citation_problem(answer: str, source_count: int) -> str | None:
    """检查回答中的引用编号是否在资料范围内，以及有实质内容时是否给出引用。"""
    numbers = [int(value) for value in _CITATION.findall(answer)]
    if any((not 1 <= number <= source_count for number in numbers)):
        return f"引用编号超出本轮资料范围（1–{source_count}）"
    if not numbers and answer.rstrip("。！!，、；;．. ").strip("「」“”") != _ABSTENTION:
        return "回答没有使用 [1] 这种原文引用编号"
    return None
