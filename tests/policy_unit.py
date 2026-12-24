"""No Metal, no HTTP, no user data. Run with the local Hermes Python."""

import io
import sys
import os
from pathlib import Path
from unittest.mock import patch
import json
import tempfile
import threading
from types import SimpleNamespace
import httpx
import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_api as api  # noqa: E402
from config import Sampling  # noqa: E402
from request_policy import policy_for  # noqa: E402
from runtime import Job, Queue  # noqa: E402


def policy(text, **kw):
    req = dict(
        messages=[dict(role="user", content=text)],
        reasoning={"enabled": True, "effort": "auto"},
    )
    req.update(kw)
    return policy_for(req, req.get("tools"), api.reasoning_level(req))


def sampling_defaults():
    with patch.dict(os.environ, {}, clear=True):
        assert Sampling.from_env() == Sampling(0.6, 0.95, 20)
        os.environ.update(Q4_TEMPERATURE="0.75", Q4_TOP_P="0.9", Q4_TOP_K="8")
        defaults = Sampling.from_env()
        assert defaults == Sampling(0.75, 0.9, 8)
        with patch.object(api, "DEFAULT_SAMPLING", defaults):
            opts, _ = api.sampling_options(dict(temperature=0, top_k=0, seed=0))
            assert opts == Sampling(0, 0.9, 0, 0)
            assert api.sampling_options(dict(temperature=None, top_p=1))[0] == Sampling(0.75, 1, 8)
            assert api.sampling_options({})[0] == defaults
        for key, value in [
            ("Q4_TEMPERATURE", "nan"), ("Q4_TEMPERATURE", "2.1"),
            ("Q4_TOP_P", "0"), ("Q4_TOP_P", "inf"),
            ("Q4_TOP_K", "1.5"), ("Q4_TOP_K", "-1"),
        ]:
            with patch.dict(os.environ, {key: value}):
                try:
                    Sampling.from_env()
                except ValueError:
                    continue
                raise AssertionError((key, value))
    assert Job([1], 8, False, Sampling()).can_pause
    assert Job([1], 8, False, Sampling(temperature=0, seed=0)).can_pause
    assert not Job([1], 8, False, Sampling(seed=0)).can_pause
    assert not Job([1], 8, True, Sampling()).can_pause
    print("Sampling defaults, environment, explicit zero, validation and pause policy passed")


def reviews():
    tools = [{"type": "function", "function": {"name": "memory"}}]
    history = [dict(role="user", content="Check my project"),
               dict(role="assistant", content="Done")]
    tail = ("\n\nYou can only call {} management tools. "
            "Other tools will be denied at runtime — do not attempt them.")
    for opening, allowed in [
        ("consider saving to memory if appropriate.", "memory"),
        ("update the skill library.", "skill"),
        ("update two things:", "memory and skill"),
    ]:
        start = "Review the conversation above and " + opening
        text = start + " Details." + tail.format(allowed)
        messages = history + [dict(role="user", content=text)]
        request = dict(messages=messages, tools=tools, stream=True)
        for continuation in ([], [dict(role="assistant", content=""),
                                  dict(role="tool", content="result")]):
            req = dict(request, messages=messages + continuation)
            decision = policy_for(req, tools, "high")
            assert decision.task == "review" and decision.priority == "background"
            assert decision.transient and decision.effort == "high"
        custom = text + " Exception — these configured tools are also allowed: foo."
        assert policy([dict(type="text", text=custom)], tools=tools).task == "review"
        for other in (start, "Quote: " + text, text + " Explain this.",
                      start + " The user explicitly requested this review" + tail.format(allowed)):
            assert policy(other, tools=tools).task == "chat"
        assert policy(text).task == "chat"
        assert policy_for(dict(request, q4_task="chat"), tools, "high").priority == "foreground"
        override = policy_for(dict(request, q4_priority="normal", q4_persist=True), tools, "high")
        assert override.priority == "normal" and not override.transient
        for extra in ([dict(role="tool", content=text)],
                      messages + [dict(role="user", content="Back to my project")]):
            assert policy_for(dict(request, messages=history + extra), tools, "high").task == "chat"
    print("Review templates, continuations, false positives and explicit overrides passed")


def decisions():
    assert policy("请读取当前文件").effort == "off"
    assert (
        policy(
            "请用 read_file 读取 /tmp/qwen4-test-xx/test.txt，仅回复验证码。请勿修改文件。"
        ).effort
        == "off"
    )
    assert (
        policy("文件 /tmp/qwen4-test-xx/test.txt 已更新，请重新调用 read_file。").effort
        == "off"
    )
    assert policy("请读取文件后修改 Python 代码").effort == "low"
    assert policy("请用 read_file 读取日志并排查死锁").effort == "high"
    assert policy("帮我写一个 Python 函数").effort == "low"
    assert policy("排查并发死锁的根因").effort == "high"
    assert policy("诊断问题", reasoning_effort="none").effort == "off"
    assert policy("hi", reasoning_effort="xhigh").effort == "xhigh"
    assert (
        policy(
            "hi",
            reasoning_effort="high",
            chat_template_kwargs={"enable_thinking": False},
        ).effort
        == "off"
    )
    assert policy("hi", q4_priority="background").priority == "background"
    assert (
        policy(
            "You are a focused subagent working on a specific delegated task."
        ).priority
        == "normal"
    )
    assert (
        policy("[IMPORTANT: You are running as a scheduled cron job. test").priority
        == "background"
    )
    assert policy("You name chat sessions. Given the user's opening message").transient
    assert not policy("anything", q4_task="compression", q4_persist=True).transient
    assert policy("title", q4_task="memory").transient
    assert policy("hi", reasoning={"enabled": True, "effort": "medium"}).effort == "high"
    with patch.dict(os.environ, Q4_AUTO_EFFORT="1"):
        assert policy("请读取当前文件", reasoning={"enabled": True, "effort": "medium"}).effort == "off"
    q = Queue()
    fg = Job(range(200000), 200, False)
    fg.priority = "foreground"
    fg.slot = 0
    hot = Job(range(500), 200, False)
    hot.priority = "foreground"
    bg = Job(range(65000), 200, False)
    bg.priority = "background"
    q.active = bg
    q.waiting = [hot]
    assert q.yield_to_waiter(bg, 1, 0.25)
    q.next = None
    q.active = fg
    q.waiting = [bg]
    assert not q.yield_to_waiter(fg, 0, 4.99)
    assert q.yield_to_waiter(fg, 0, 5)
    q.waiting = [bg, hot]
    bg.queued = hot.queued
    assert q.choose() is hot
    bg.queued -= 12
    assert q.choose() is bg
    print("Effort, priorities, admission and aging passed")


def interfaces():
    sys.path.append(str(Path(sys.prefix).parent))
    from agent.error_classifier import classify_api_error
    from agent.auxiliary_client import _is_structured_output_rejection

    enc = api.Encoder()
    outputs = []
    include_eos = True
    budgets = []
    seen_ids = []

    def generate(job, ids, *args, **kwargs):
        budgets.append(job.need - job.length)
        seen_ids.append(list(ids))
        job.cached = len(ids) - 50
        yield from enc.tok.encode(outputs.pop(0), add_special_tokens=False).ids
        if include_eos:
            yield 248046

    worker = SimpleNamespace(
        encoder=enc,
        encoding=threading.Lock(),
        queue=Queue(),
        admit=threading.BoundedSemaphore(16),
        background=threading.BoundedSemaphore(14),
        record_invalid_call=lambda: None,
        generate=generate,
    )

    def call(**options):
        messages = options.pop("messages", [dict(role="user", content=" a" * 3072)])
        req = dict(
            model=api.MODEL,
            messages=messages,
            **options,
        )
        h = object.__new__(api.Handler)
        h.started = False
        h.path = "/v1/chat/completions"
        body = json.dumps(req).encode()
        h.rfile = io.BytesIO(body)
        h.wfile = io.BytesIO()
        h.request_version = "HTTP/1.1"
        h.requestline = "POST /v1/chat/completions HTTP/1.1"
        h.headers = {"Content-Length": str(len(body))}
        h.auth = lambda: True
        h.send_json = lambda status, data: setattr(h, "result", (status, data))
        h.do_POST()
        if h.started:
            events = [
                json.loads(s[6:])
                for s in h.wfile.getvalue().splitlines()
                if s.startswith(b"data: {")
            ]
            assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
            return 200, events[-1]
        return h.result

    def error(**kwargs):
        code, payload = call(stream=True, **kwargs)
        assert code == 400
        resp = httpx.Response(
            code,
            request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions"),
            json=payload,
        )
        return openai.BadRequestError(
            str(payload), response=resp, body=payload["error"]
        )

    with (
        tempfile.TemporaryDirectory() as d,
        patch.dict(os.environ, Q4_PERF_DIR=d),
        patch.object(api, "worker", worker, create=True),
    ):
        assert not classify_api_error(error(reasoning_effort="bad")).should_compress
        for invalid in (
            dict(seed=True), dict(seed=2**64), dict(top_p=0), dict(temperature=float("nan")),
            dict(top_k=1.5), dict(top_k=True), dict(top_p=1.5), dict(temperature=False),
            dict(stop=[""]), dict(tool_choice="required"), dict(tool_choice="invalid"),
        ):
            error(**invalid)  # Reject before opening an SSE stream.

        assert api.default_max_tokens(76991, [{}], "chat") == api.DEFAULT_MAX_TOKENS
        assert api.default_max_tokens(68847, [], "compression") == api.DEFAULT_MAX_TOKENS
        with patch.object(api, "DEFAULT_MAX_TOKENS", 32768):
            for length in (500, 4096, 4097, 16383, 16384, 20000):
                for task in ("chat", "memory", "compression"):
                    assert api.default_max_tokens(length, [], task) == 32768
                assert api.default_max_tokens(length, [], "title") == 256
            for opts, budget in [
                (dict(reasoning_effort="high"), 32768),
                (dict(q4_task="title"), 256),
                (dict(q4_task="memory"), 32768),
                (dict(q4_task="title", max_tokens=800), 800),
                (dict(max_tokens=800, max_completion_tokens=1500), 1500),
            ]:
                outputs.append("ok")
                assert call(**opts)[0] == 200 and budgets[-1] == budget
            with patch.object(api, "LIMIT", 4096):
                outputs.append("ok")
                status, result = call()
                assert status == 200 and budgets[-1] + result["usage"]["prompt_tokens"] == 4096
        with patch.object(api, "LIMIT", 100):
            assert classify_api_error(error()).should_compress
        for kind in ("json_object", "json_schema"):
            exc = error(response_format={"type": kind})
            assert _is_structured_output_rejection(exc)
            assert not classify_api_error(exc).should_compress
        tools = [dict(type="function", function=dict(name="f"))]
        valid = "<tool_call><function=f></function></tool_call>"
        for stream in (True, False):
            outputs.extend(["oops", valid])
            status, result = call(
                stream=stream,
                stream_options=dict(include_usage=True),
                tool_choice="required",
                tools=tools,
            )
            assert status == 200
            u = openai.types.CompletionUsage(**result["usage"])
            assert 3000 < u.initial_prompt_tokens < 4000 and u.prompt_tokens > 6000
            assert u.initial_cached_tokens == u.initial_prompt_tokens - 50
            assert u.prompt_tokens_details.cached_tokens == u.prompt_tokens - 100
        # Visible output must not be replayed, even on a malformed tool group.
        before = len(budgets)
        outputs.append("already visible<tool_call>broken</tool_call>")
        assert call(tools=tools)[0] == 422 and len(budgets) == before + 1

        # Thinking-only output and multimodal requests must still trigger repair retry
        # with the exact parse_call failure reason included in the retry prompt.
        bad = "let me check</think><tool_call><function=bogus></function></tool_call>"
        good = "fixed</think>" + valid
        for stream in (True, False):
            before = len(budgets)
            outputs.extend([bad, good])
            status, result = call(
                stream=stream,
                stream_options=dict(include_usage=True),
                reasoning_effort="high",
                tools=tools,
            )
            assert status == 200 and len(budgets) == before + 2
            retry_text = enc.tok.decode(seen_ids[-1], skip_special_tokens=False)
            assert "Unknown tool 'bogus'" in retry_text
            if not stream:
                msg = result["choices"][0]["message"]
                assert msg["reasoning_content"] == "fixed"
                assert msg["tool_calls"][0]["function"]["name"] == "f"

        import base64
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
        img_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        mm_messages = [dict(role="user", content=[
            dict(type="image_url", image_url=dict(url=img_url)),
            dict(type="text", text="describe and call"),
        ])]
        before = len(budgets)
        outputs.extend([bad, good])
        status, result = call(
            messages=mm_messages,
            reasoning_effort="high",
            tools=tools,
        )
        assert status == 200 and len(budgets) == before + 2
        assert seen_ids[-1].count(248056) == seen_ids[-2].count(248056) == 64
        assert "Unknown tool 'bogus'" in enc.tok.decode(seen_ids[-1], skip_special_tokens=False)

        # An output limit in the middle of a group must not expose its first call.
        include_eos = False
        outputs.append("partial" + valid + "<tool_call>")
        status, result = call(tools=tools)
        choice = result["choices"][0]
        assert status == 200 and choice["finish_reason"] == "length"
        assert choice["message"] == {"role": "assistant", "content": "partial"}
        outputs.append(valid + "<tool_call>")
        assert call(tools=tools, tool_choice="required")[0] == 422

    print(
        "Hermes overflow classification, structured output fallback, SSE and JSON retry usage passed"
    )


if __name__ == "__main__":
    sampling_defaults()
    reviews()
    decisions()
    with (
        tempfile.TemporaryDirectory() as home,
        patch.dict(os.environ, HERMES_HOME=home),
    ):
        interfaces()
