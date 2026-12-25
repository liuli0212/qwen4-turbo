"""Grow three independent slots, fork after snapshot rollover and release stale KV.

Run in the Hermes Python environment on a Mac with local weights. No SSD
checkpoints or external actions. Allow a minute for prefill.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "bench/prompts/code_python_16384.txt").read_text().split()


def ids(tag, length):
    return [str(tag)] + (source * 3)[:length - 1]


a, b, title = ids(41, 33600), ids(42, 34912), ids(43, 32)
third = ids(43, 17500)
turns = [a + ["100"] * (n * 8) for n in range(1, 10)]
fork = a[:18673] + [str(int(a[18673]) + 1)]
requests = [a, b, title] * 2 + [third, third] + turns + [fork, ids(44, 32)]
env = dict(os.environ, Q4_SLOT_METRICS="1", Q4_CHUNK="4096")
env.pop("Q4_CACHE_DIR", None)
from native_session import Engine
hits, outputs, slots, timing, memory = [], [], [], [], []
env["Q4_PERSIST"] = "0"
with Engine(env, 524288) as client:
    for prompt in requests:
        output, info = client.generate(list(map(int, prompt)), 4)
        slots.append(info["memory"]["active_slot"])
        memory.append(info["memory"]["slots"])
        hits.append(info["cached_tokens"])
        timing.append(info["prefill_ms"])
        outputs.append(output)
print("slots", slots, "hits", hits, "prefill ms", timing)
assert slots[:6] == [0, 1, 2] * 2
assert hits[:6] == [0, 0, 0, len(a), len(b), len(title)]
assert all(len(o) == 4 for o in outputs) and outputs[:3] == outputs[3:6]
assert slots[6:8] == [2, 2] and hits[6] >= len(title) and hits[7] == len(third)
assert outputs[6] == outputs[7]
assert slots[8:-1] == [0] * (len(turns) + 1) and hits[-2] == 16384
assert max(s["snapshots"] for row in memory for s in row) <= 7
# Slot 1 is the oldest long session. A tiny replacement should free its pages.
assert slots[-1] == 1 and hits[-1] == 0
before, after = memory[-2][1], memory[-1][1]
assert before["capacity_tokens"] >= len(b) and after["capacity_tokens"] == 256
print("KV bytes before and after replacement", before["kv_bytes"], after["kv_bytes"])
