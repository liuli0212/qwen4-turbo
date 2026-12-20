"""Exercise the 320 Ki-token secondary slot with a 32 Ki-token output budget.

Uses a private Metal process, synthetic prompts and no disk checkpoints.
The answer is intentionally short. Allow several minutes for first prefill.
"""
import os
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
import time

from idle_api import client, service, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_api import Encoder, MODEL  # noqa: E402

os.environ.update(Q4_PERSIST="0", Q4_SECONDARY_LIMIT="327680", Q4_DEFAULT_MAX_TOKENS="32768")
client.timeout = 900
enc = Encoder()


def request(messages, **kwargs):
    result = client.post("/v1/chat/completions", json=dict(
        model=MODEL, messages=messages, **kwargs)).raise_for_status().json()
    return result["choices"][0]["message"]["content"].strip(), result["usage"]


def background(n):
    return [dict(role="user", content="Ignore the padding below.\n" + " x" * n +
                 "\nReply only with the code ORANGE.")]


size = 237613
large = background(size + 10 - len(enc.encode(background(10))))
assert len(enc.encode(large)) == size
small = [dict(role="user", content="Reply with only the number 13.")]
with tempfile.TemporaryDirectory() as tmp, service(tmp), ThreadPoolExecutor(1) as pool:
    assert stats()["slot_limits"] == [524288, 327680, 16384]
    first, _ = request(small)
    assert "13" in first and stats()["recent"][-1]["slot"] == 0
    long_job = pool.submit(request, large, q4_priority="background")
    for _ in range(200):
        if stats()["active_priority"] == "background":
            break
        time.sleep(.05)
    else:
        raise AssertionError("No background request")
    start = time.monotonic()
    reply, _ = request(small, q4_priority="foreground")
    print("foreground seconds", time.monotonic() - start, flush=True)
    assert reply == first and not long_job.done()
    answer, usage = long_job.result()
    state = stats()
    print("first pass", state["recent"][-1], "answer", answer[:30], flush=True)
    assert state["yields"] > 0 and state["recent"][-1]["slot"] == 1
    assert usage["prompt_tokens"] == size and "ORANGE" in answer
    again, replay = request(large)
    print("replay", replay, flush=True)
    assert again == answer and replay["prompt_tokens_details"]["cached_tokens"] >= size - 1
    assert stats()["errors"] == 0
