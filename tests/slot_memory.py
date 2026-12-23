"""Selective eviction against a private Metal worker and temporary SSD cache."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from page_store import root, tokens


def send(command):
    print(command, file=p.stdin, flush=True)
    output = []
    for line in p.stdout:
        if line.startswith("ERR "):
            raise RuntimeError(line)
        if line.startswith("TOK "):
            output.append(int(line.split()[1]))
        if line.startswith("MEMORY "):
            memory = json.loads(line[7:])
        if line.startswith("STORE "):
            s = json.loads(line[6:])
            store = [int(s["enabled"]), s["written_bytes"], s["restored_tokens"], s["errors"]]
        if line.startswith(("DONE ", "IDLE ")):
            tag, payload = line.split(" ", 1)
            info = json.loads(payload)
            done = tag == "DONE"
            result = info["cached_tokens"] if done else int(info["ok"])
            print(command[:13], result, "GiB", info["footprint_gib"],
                  [s["tokens"] for s in memory["slots"]], flush=True)
            return result, output, memory, store
    raise RuntimeError("worker exited")


def request(slot, ids, transient=False):
    mode = "TRANSIENT " if transient else ""
    return send(f"{mode}R {slot} S 4 0 0 1 0 -1 " + " ".join(map(str, ids)))


with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
    [root / "qwen4_turbo", "--agent", "--max-seq", "65536"],
    env=dict(os.environ, Q4_SLOT_METRICS="1", Q4_CACHE_DIR=tmp, Q4_CACHE_MIN="1024",
             Q4_CACHE_STRIDE="16384", Q4_IDLE_STRIDE="1024", Q4_CACHE_MAX_GB="3"),
    text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
) as p:
    try:
        a, b = tokens[:8192], [42] + tokens[1:6144]
        assert send("FLUSH")[2]["score_bytes"] > 0
        assert request(0, a[:6144])[0] == 0
        hit, expected, memory, _ = request(0, a)
        assert 6144 <= hit <= 6147
        slot = memory["slots"][0]
        assert slot["tokens"] >= len(a) and slot["capacity_tokens"] >= slot["tokens"]
        assert slot["kv_bytes"] == slot["capacity_tokens"] * 21120
        chunk = min(8192, max(2048, int(os.getenv("Q4_CHUNK", "4096"))))
        assert memory["ik_ring_bytes"] == ((chunk + 6) & ~3) * 256 * 10
        assert slot["snapshot_bytes"] > 0 and slot["snapshots"] > 0
        _, answer, state, _ = request(1, b)
        assert send("RECLAIM 1")[0] == 0  # selected slot
        before = send("FLUSH")[3]
        ok, _, after, written = send("RECLAIM 0")
        assert ok and written[1] > before[1]  # idle top-up
        assert after["slots"][0]["kv_bytes"] == after["slots"][0]["snapshot_bytes"] == 0
        assert after["slots"][1] == state["slots"][1]
        assert request(1, b)[:2] == (len(b), answer)
        hit, restored, _, counters = request(0, a)
        assert (hit, restored) == (len(a), expected)
        assert counters[2] == len(a) and not counters[3]
        request(2, [11] * 128, True)
        request(0, a)
        before = send("FLUSH")[3]
        ok, _, _, counters = send("RECLAIM 2")
        assert ok and counters == before
        # An SSD index can disappear due to quota eviction. Keep the only
        # remaining RAM copy without invalidating the other slot.
        request(1, b)
        index = next(Path(tmp).rglob("8192-*.idx"))
        index.unlink()
        assert send("RECLAIM 0")[0] == 0
        assert request(0, a)[:2] == (len(a), expected)
        # A read-only fork must not replace a missing parent checkpoint.
        request(0, a + [555] * 1400, True)
        request(1, b)
        before = send("FLUSH")[3]
        ok, _, _, counters = send("RECLAIM 0")
        assert not ok and counters == before
        assert request(0, a)[:2] == (len(a), expected)
        print("Targeted release, top-up, hot hit, SSD replay and protected parent passed")
    finally:
        p.stdin.close()
