"""Exercise a second long conversation, preemption, and in-place replay.

Uses a private Metal process, synthetic prompts and no disk checkpoints.
Pass --quick for a shorter input with a large output reservation.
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

# The quick case exceeds the old 320K limit without generating a long answer.
size, budget = (22500, 400000) if "--quick" in sys.argv else (237613, 32768)
os.environ.update(Q4_PERSIST="0", Q4_DEFAULT_MAX_TOKENS=str(budget))
client.timeout = 900
enc = Encoder()


def request(messages, **kwargs):
    result = client.post("/v1/chat/completions", json=dict(
        model=MODEL, messages=messages, **kwargs)).raise_for_status().json()
    return result["choices"][0]["message"]["content"].strip(), result["usage"]


def background(n):
    return [dict(role="user", content="Ignore the padding below.\n" + " x" * n +
                 "\nReply only with the code ORANGE.")]


large = background(size + 10 - len(enc.encode(background(10))))
assert len(enc.encode(large)) == size
small = [dict(role="user", content="Reply with only the number 13.")]
with tempfile.TemporaryDirectory() as tmp, service(tmp), ThreadPoolExecutor(1) as pool:
    assert stats()["max_concurrent"] == 3 and stats()["max_seq_len"] == 524288
    first, _ = request(small)
    assert "13" in first and stats()["memory"]["active_slot"] == 0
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
    assert state["yields"] > 0 and state["memory"]["active_slot"] == 1
    capacity = state["memory"]["slots"][1]["capacity_tokens"]
    assert size <= capacity < size + budget, capacity
    print("Input, output budget, allocated KV capacity", size, budget, capacity)
    assert usage["prompt_tokens"] == size and "ORANGE" in answer
    again, replay = request(large)
    print("replay", replay, flush=True)
    assert again == answer and replay["prompt_tokens_details"]["cached_tokens"] >= size - 1
    assert stats()["errors"] == 0
