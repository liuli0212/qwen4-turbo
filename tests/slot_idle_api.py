"""Two independent prompts, real watchdog and isolated SSD directory."""
import os
import tempfile
import time

from idle_api import client, service, stats
from ssd_guard import require_ssd


def generate(tag, n):
    result = client.post("/v1/chat/completions", json={
        "model": "Qwen4-35B-A3B-oQ6e-mtp", "max_tokens": 4, "temperature": 0,
        "messages": [{"role": "user", "content": tag + " x" * n + " End."}],
    }).raise_for_status().json()
    usage = result["usage"]
    return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]


require_ssd("slot_idle_api SSD persistence test")
a, b = ("main", 33500), ("secondary", 18500)
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(Q4_PERF_DIR=tmp, Q4_SLOT_IDLE_SECONDS="5", Q4_CACHE_MAX_GB="6",
                      Q4_PERSIST="1", Q4_CACHE_MIN="16384")
    with service(tmp, persist=True):
        size_a, hit = generate(*a)
        assert not hit
        size_b, hit = generate(*b)
        assert not hit
        before = stats()
        slots = before["memory"]["slots"]
        assert before["memory"]["active_slot"] == 1
        print("before", before["footprint_gib"], slots, flush=True)
        assert slots[0]["tokens"] >= size_a and slots[1]["tokens"] >= size_b
        for _ in range(50):
            time.sleep(1)
            after = stats()
            if after["memory"]["reclaimed"]:
                break
        mem = after["memory"]
        print("after", after["footprint_gib"], mem, flush=True)
        assert mem["reclaimed"] == 1 and mem["released_bytes"] == (
            slots[0]["kv_bytes"] + slots[0]["snapshot_bytes"])
        assert mem["slots"][0]["kv_bytes"] == mem["slots"][0]["snapshot_bytes"] == 0
        assert mem["slots"][1]["kv_bytes"] == slots[1]["kv_bytes"]
        assert after["loaded"] and after["errors"] == after["trims"] == 0
        restored = after["store"]["restored_tokens"]
        assert generate(*b)[1] >= size_b - 1
        assert stats()["store"]["restored_tokens"] == restored
        assert generate(*a)[1] >= size_a - 1
        final = stats()
        assert final["store"]["restored_tokens"] >= restored + size_a - 1
        assert final["errors"] == final["store"]["errors"] == 0
        print("Watchdog, memory metrics, hot RAM and cold SSD hits passed")
