"""Synthetic repair and interruption tests, no live service or tools."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from page_store import call, root, tokens
from ssd_guard import require_ssd, ssd_env

sys.path.insert(0, str(root))
from agent_api import Encoder, repair_input, tool_boundary

e = Encoder()
tools = [
    dict(
        type="function",
        function=dict(
            name="get_record",
            description="Get a record",
            parameters=dict(type="object", properties={}),
        ),
    )
]


def ask(p, ids, anchor):
    print("ANCHOR", anchor, 1, 1, *ids, file=p.stdin, flush=True)
    for line in p.stdout:
        if line.startswith("DONE "):
            info = json.loads(line[5:])
            return info["cached_tokens"], info["prefill_ms"]
    raise RuntimeError(p.wait())


def interrupt(p, d, sig):
    print(1, 1, *tokens[:14000], file=p.stdin, flush=True)
    deadline = time.monotonic() + 45
    while not any(d.rglob("*.kv")):
        assert p.poll() is None and time.monotonic() < deadline
        time.sleep(0.03)
    p.send_signal(sig)
    for line in p.stdout:
        if line.startswith("DONE "):
            break
    call(p, "FLUSH")
    print(sig.name, "groups", len(list(d.rglob("*.kv"))))
    assert any(d.rglob("*.kv")) == (sig == signal.SIGUSR2)
    assert not any(d.rglob("*.idx"))


require_ssd("review_cache SSD persistence test")
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    with subprocess.Popen(
        [root / "qwen4_turbo", "--agent", "--max-seq", "32768", "--persist"],
        stdin=-1,
        stdout=-1,
        text=True,
        env=ssd_env(
            os.environ,
            tmp,
            Q4_CHUNK="8192",
            Q4_CACHE_MIN="8192",
            Q4_CACHE_STRIDE="16384",
        ),
    ) as p:
        for line in p.stdout:
            if line.strip() == "READY":
                break
        # Cancel during the first chunk, before it becomes eligible for I/O.
        print(1, 1, *tokens[:14000], file=p.stdin, flush=True)
        assert next(p.stdout) == "STARTED\n"
        p.send_signal(signal.SIGUSR1)
        for line in p.stdout:
            if line.startswith("DONE "):
                break
        assert call(p, "FLUSH")[1] == 0
        call(p, "DROP")
        for n, effort in [(2200, "off"), (6500, "off"), (2400, "high")]:
            msgs = [
                dict(role="system", content="You are my helpful assistant."),
                dict(role="user", content=" hello" * n + " Check the record"),
            ]
            a = e.encode(msgs, tools, effort)
            b = e.encode(repair_input(msgs), tools, effort)
            common = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            anchor = tool_boundary(a, False)
            ask(p, a, anchor)
            hit, ms = ask(p, b, anchor)
            print("repair", effort, len(a), common, hit, ms)
            assert hit == common and hit >= len(a) - 5
        interrupt(p, d, signal.SIGUSR1)
        call(p, "DROP")
        interrupt(p, d, signal.SIGUSR2)
        _, hit, _ = call(p, tokens[:14000])
        assert hit >= 8192
        call(p, "FLUSH")
        assert any(d.rglob("*.idx"))
        p.stdin.close()
