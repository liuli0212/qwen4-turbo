"""Synthetic repair and interruption tests, no live service or tools."""

import os
import sys
import tempfile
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


from native_session import Engine, GREEDY


def ask(p, ids, anchor):
    _, info = p.generate(ids, anchor=anchor)
    return info["cached_tokens"], info["prefill_ms"]


def interrupt(p, d, resume):
    h = p.open(tokens[:14000], 1, GREEDY)
    assert p.step(h) == (False, [])
    if resume:
        p.generate([1, 2, 3])
        assert p.step(h)[0]
    p.close(h, resume)
    call(p, "FLUSH")
    assert any(d.rglob("*.kv")) == resume
    assert any(d.rglob("*.idx")) == resume


require_ssd("review_cache SSD persistence test")
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    with Engine(limit=32768,
        env=ssd_env(
            os.environ,
            tmp,
            Q4_CHUNK="8192",
            Q4_CACHE_MIN="8192",
            Q4_CACHE_STRIDE="16384",
        ),
    ) as p:
        # CLOSE before the first STEP must not touch a slot.
        p.close(p.open(tokens[:14000], 1, GREEDY), False)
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
        interrupt(p, d, False)
        call(p, "DROP")
        interrupt(p, d, True)
        _, hit, _ = call(p, tokens[:14000])
        assert hit >= 8192
        call(p, "FLUSH")
        assert any(d.rglob("*.idx"))
