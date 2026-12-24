"""Private Metal + HTTP test. Does not use or modify live cache or execute tools."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

import httpx
from ssd_guard import require_ssd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from agent_api import MODEL  # noqa: E402


def ask(messages, n=16, **opts):
    start = time.monotonic()
    r = c.post(
        "/v1/chat/completions",
        json=dict(
            model=MODEL,
            messages=messages,
            reasoning_effort="medium",
            max_tokens=n,
            **opts,
        ),
    )
    r.raise_for_status()
    return time.monotonic() - start, r.json()


def stats():
    return c.get("/v1/metrics").raise_for_status().json()


def maintenance(action):
    return c.post("/v1/cache/" + action).raise_for_status().json()


def user(text):
    return dict(role="user", content=text)


def check():
    for _ in range(100):
        assert proc.poll() is None
        try:
            stats()
            break
        except httpx.TransportError:
            time.sleep(0.1)
    # Invalid parameters and unsupported structured output must never open SSE.
    for body, code in [
        (dict(response_format={"type": "json_schema"}), "unsupported_parameter"),
        (dict(response_format={"type": "json_object"}), "unsupported_parameter"),
        (dict(reasoning_effort="wrong"), None),
        (dict(messages=[user(" a" * 524288)]), "context_length_exceeded"),
    ]:
        data = dict(model=MODEL, messages=[user("test")], stream=True)
        data.update(body)
        err = c.post("/v1/chat/completions", json=data)
        assert err.status_code == 400
        detail = err.json()["error"]
        assert detail.get("code") == code
        assert ("context length" in detail["message"]) == (
            code == "context_length_exceeded"
        )
    assert not stats()["loaded"]
    ask([user("Only answer 5")], response_format={"type": "text"})
    summary = [
        dict(
            role="system",
            content="You are a summarization agent creating a context checkpoint.",
        ),
        user(" x" * 17500 + " Summarize the letter."),
    ]
    with ThreadPoolExecutor(2) as pool:
        bg = pool.submit(ask, summary, 32)
        for _ in range(200):
            if stats()["active_priority"] == "background":
                break
            time.sleep(0.03)
        else:
            raise AssertionError("summary not scheduled as background")
        fg_time, fg = ask(
            [user("Reply only with the result of 5 + 8.")], q4_priority="foreground"
        )
        assert not bg.done()
        assert "13" in fg["choices"][0]["message"]["content"]
        bg_time, _ = bg.result()
    state = maintenance("save")
    assert state["yields"] and state["recent"][-1]["task"] == "compression"
    assert state["store"]["written_bytes"] == 0 and not list(Path(tmp).rglob("*.kv"))
    print(
        "foreground seconds",
        round(fg_time, 3),
        "background",
        round(bg_time, 3),
        "yields",
        state["yields"],
        "summary cache bytes",
        state["store"]["written_bytes"],
    )
    messages = [dict(role="system", content=" intro" * 17000), user("Reply only 17.")]
    _, first = ask(messages)
    msg = first["choices"][0]["message"]
    assert "17" in msg["content"] and not msg.get("reasoning_content"), msg
    write = maintenance("flush")["store"]["written_bytes"]
    assert write > 0
    messages += [msg, user("排查死锁应该先看什么？")]
    _, hard = ask(messages, n=64)
    assert hard["usage"]["prompt_tokens_details"]["cached_tokens"] >= 17000
    assert hard["choices"][0]["message"].get("reasoning_content")
    maintenance("trim")
    _, replay = ask(messages, n=8)
    assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] >= 17000
    assert maintenance("flush")["store"]["written_bytes"] == write
    logs = [
        json.loads(line)
        for f in Path(tmp).glob("inference-*.jsonl")
        for line in f.read_text().splitlines()
    ]
    assert [r["effort"] for r in logs[-3:]] == ["off", "high", "high"]
    assert logs[-2]["prefill_tokens"] < 1024
    assert logs[-1]["ssd_restored_tokens"] >= 17000
    assert [r["cache_result"] for r in logs[-3:]] == ["no_candidate", "ram", "ssd"]
    print(
        "automatic off -> high, replay after trim",
        logs[-1]["ssd_restored_tokens"],
        "cached, repeated write bytes 0",
        "first write",
        write,
    )
    assert stats()["errors"] == 0


require_ssd("policy_live SSD persistence test")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
with (
    tempfile.TemporaryDirectory() as tmp,
    httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=240,
        trust_env=False,
        headers={
            "Authorization": "Bearer "
            + (Path.home() / ".hermes/qwen-turbo.key").read_text().strip()
        },
    ) as c,
):
    proc = subprocess.Popen(
        [sys.executable, root / "agent_api.py"],
        env=dict(
            os.environ,
            Q4_PORT=str(port),
            Q4_CACHE_DIR=tmp,
            Q4_PERF_DIR=tmp,
            Q4_AUTO_EFFORT="1",
            Q4_PERSIST="1",
            Q4_CHUNK="4096",
        ),
    )
    try:
        check()
    finally:
        proc.terminate()
        proc.wait(timeout=30)
