"""Small, local scheduling and reasoning hints. Never change tools or history."""

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Policy:
    priority: str
    task: str
    transient: bool
    effort: str


def text_part(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p if isinstance(p, str) else str(p.get("text", ""))
            for p in content
            if isinstance(p, (str, dict))
        )
    return ""


# Hermes sends a review as a new user turn on the full parent transcript.
# Require both a known opening and the dispatcher's tool restriction. Never
# infer a review from a tool name, quoted transcript or previous user turn.
_REVIEW_OPENINGS = (
    "Review the conversation above and consider saving to memory if appropriate.",
    "Review the conversation above and update the skill library.",
    "Review the conversation above and update two things:",
)
_REVIEW_TAIL = re.compile(
    r"\n\nYou can only call (?:memory and skill|skill|memory) management tools\. "
    r"Other tools will be denied at runtime — do not attempt them\."
    r"(?: Exception — these configured tools are also allowed: [^\n]+\.)?\Z"
)


def is_review(messages):
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        text = text_part(message).strip()
        return (
            text.startswith(_REVIEW_OPENINGS)
            and "The user explicitly requested this review" not in text
            and _REVIEW_TAIL.search(text) is not None
        )
    return False


def task_kind(messages, tools):
    # Match Hermes' control preambles only, never arbitrary tool results.
    first = messages[0]
    lead = text_part(first).lstrip()[:256]
    if not tools and first.get("role") in ("system", "user"):
        if lead.startswith(
            "You are a summarization agent creating a context checkpoint."
        ):
            return "compression"
        if lead.startswith("You name chat sessions. Given the user's opening message"):
            return "title"
    if tools and is_review(messages):
        return "review"
    for m in messages:
        if m.get("role") not in ("system", "developer", "user"):
            continue
        intro = text_part(m).lstrip()[:512]
        if intro.startswith("[IMPORTANT: You are running as a scheduled cron job."):
            return "cron"
        if intro.startswith("You are running as Hermes' background skill CURATOR."):
            return "curator"
        if intro.startswith(
            (
                "You are a focused subagent working on a specific delegated task.",
                "You are a subagent",
                "You are a sub-agent",
            )
        ):
            return "subagent"
        if m.get("role") == "user":
            break
    return "chat"


_HARD = re.compile(
    r"根因|排查|架构|设计方案|权衡|复杂|深入分析|推导|证明|诊断|调试|性能优化|并发|死锁|"
    r"\b(?:debug(?:ging)?|diagnos\w*|architecture|trade[- ]?offs?|root cause|prove|proof|"
    r"deadlock|race condition|investigate|refactor)\b",
    re.I,
)
_CODE = re.compile(
    r"写.{0,8}(?:代码|脚本|函数|测试)|实现|编程|改写|修改|修复|重构|代码|脚本|单元测试|"
    r"\b(?:implement|code|script|function|patch|fix|python|rust|typescript|tests?)\b",
    re.I,
)
_SIMPLE = re.compile(
    r"read_file|^(?:请|帮我|please\s+)?(?:读取|读一下|查看|列出|打开|read\b|list\b|show\b)",
    re.I,
)
_CHANGE = re.compile(
    r"修改|修复|实现|重构|改写|写入|编写|新增|\b(?:edit|implement|fix|patch|write|modify)\b",
    re.I,
)
# Match common path fragments and negative constraints only in a disposable
# classifier sample. Never alter messages sent to the model or tool arguments.
_PATH = re.compile(r"(?:^|[\s`'\"])(?:/|~/|\.{1,2}/)[^\s，。；、`'\"]+")
_READ_ONLY = re.compile(
    r"(?:请勿|不要|不得|不许|禁止|无需)\s*(?:修改|改写|写入)|"
    r"\b(?:do not|don't|never)\s+(?:change|edit|write|modify)\b",
    re.I,
)


def policy_for(req, tools, requested):
    messages = req["messages"]
    task = req.get("q4_task") or task_kind(messages, tools)
    if task not in (
        "chat",
        "compression",
        "title",
        "memory",
        "review",
        "cron",
        "curator",
        "subagent",
    ):
        raise ValueError("Bad task")
    temporary = task in ("compression", "title", "memory", "review")
    if temporary or task in ("cron", "curator"):
        priority = "background"
    elif task == "subagent":
        priority = "normal"
    else:
        priority = "foreground" if tools or req.get("stream") else "normal"
    priority = req.get("q4_priority", priority)
    if priority not in ("foreground", "normal", "background"):
        raise ValueError("Bad priority")
    persist = req.get("q4_persist", not temporary)
    if not isinstance(persist, bool):
        raise ValueError("Bad persistence")
    effort = requested
    if requested == "auto":
        # Use only the current user turn. Error messages and old tool output
        # must not change the decision for each tool continuation.
        user = next(
            (text_part(m) for m in reversed(messages) if m.get("role") == "user"), ""
        )
        sample = user if len(user) <= 4096 else user[:2048] + "\n" + user[-2048:]
        sample = _READ_ONLY.sub(" ", _PATH.sub(" ", sample))
        if (
            (temporary and task != "review")
            or req.get("tool_choice") == "required"
            or isinstance(req.get("tool_choice"), dict)
        ):
            effort = "off"
        elif _HARD.search(sample) or len(user) > 1500:
            effort = "high"
        elif _SIMPLE.search(sample.strip()) and not _CHANGE.search(sample):
            effort = "off"
        elif _CODE.search(sample) or _CHANGE.search(sample) or len(user) > 240:
            effort = "low"
        else:
            effort = "off"
    return Policy(priority, task, not persist, effort)
