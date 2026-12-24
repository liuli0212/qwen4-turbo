"""Real Metal worker with isolated files, no Hermes history or external calls."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from array import array
from page_store import root, call, tokens
from ssd_guard import require_ssd, ssd_env


def worker(d):
    p = subprocess.Popen(
        [root / "qwen4_turbo", "--agent", "--max-seq", "65536", "--persist"],
        text=True, stdin=-1, stdout=-1,
        env=ssd_env(os.environ, d, Q4_CACHE_MIN="16384",
                    Q4_CACHE_STRIDE="16384", Q4_IDLE_STRIDE="4096", Q4_WRITE_LEDGER=str(d)),
    )
    for line in p.stdout:
        if line.strip() == "READY":
            return p
    raise RuntimeError(p.wait())


def counters(d):
    entries = [list(map(int, row.split())) for f in d.glob("writes-*.log")
               for row in f.read_text().splitlines()]
    return tuple(map(sum, zip(*entries)))


require_ssd("balanced_cache SSD persistence test")
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    data = tokens * 3
    with worker(d) as p:
        def written(cmd="FLUSH"):
            _, w, stats = call(p, cmd)
            assert counters(d)[0] == w
            return w
        call(p, data[:16384])
        first = written()
        call(p, data[:20479])
        assert written("IDLESAVE") == first
        call(p, data[:20480])
        assert written() == first
        call(p, [1, 2, 3])  # switch to short title branch
        idle = written("IDLESAVE")
        assert first < idle == written("IDLESAVE")
        call(p, data[:36863])
        assert written() == idle
        call(p, data[:36864])
        active = written()
        assert active > idle and counters(d)[1] == 3
        call(p, data[:37000])
        assert written("IDLESAVE") == active
        # Simulate failed index creation without touching any user files.
        key = hashlib.sha256(array("i", data[:37000])).hexdigest()
        conflict = next(d.glob("v*-*")) / f"37000-{key}.idx.tmp"
        conflict.mkdir()
        _, _, stats = call(p, "SAVE")
        assert stats[3] and counters(d)[1] == 3
        conflict.rmdir()
        manual = written("SAVE")
        assert manual > active and counters(d)[1] == 4
        assert written("SAVE") == written("TRIM") == manual
        _, c, _ = call(p, data[:37000])
        assert c == 37000
        assert written() == manual
        p.stdin.close()
    # Remove the newest tail's validity. The previous 36K point should survive.
    last_index = next(d.rglob("37000-*.idx"))
    tail = last_index.read_bytes()[-64:-32].hex()
    f = last_index.with_name(tail + ".kv")
    with f.open("r+b") as stream:
        byte = stream.read(1)
        stream.seek(0)
        stream.write(bytes([byte[0] ^ 1]))
    with worker(d) as p:
        _, c, stats = call(p, data[:37000])
        assert c == 36864 and stats[3] and stats[1] == 0
        call(p, "SAVE")
        assert counters(d)[1] == 5
        p.stdin.close()
    with worker(d) as p:
        _, c, stats = call(p, data[:37000])
        assert c == 37000 and stats[1] == 0 and counters(d)[1] == 5
        p.stdin.close()
    print("Active/idle thresholds, title isolation, failure retry, dedup, accounting and fallback passed")
