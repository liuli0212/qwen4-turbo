"""Replay a shared header after restart with the normal 16K save stride."""

import os
from pathlib import Path
import tempfile

from kv_boundary import generate
from page_store import call, tokens, worker
from ssd_guard import require_ssd


def main():
    require_ssd("prefix_checkpoint SSD persistence test")
    os.environ["Q4_CHUNK"] = "4096"
    original = (tokens * 2)[:22141]
    original[22137] = 248045  # tool anchor at 22138, just before the assistant
    edited = original[:22012]
    edited[20703] += 1

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        with worker(tmp, minimum=16384, stride=16384) as p:
            call(p, "ANCHOR 22138 1 1 " + " ".join(map(str, original)))
            _, written, stats = call(p, "FLUSH")
            assert stats[3] == 0
            positions = sorted(int(f.name.split("-")[0]) for f in cache.rglob("*.idx"))
            assert positions == [20480, 22138], positions
            assert len(list(cache.rglob("*.kv"))) == 22  # prefix shares whole KV groups
            assert len(list(cache.rglob("*.state"))) == 2
            assert call(p, "IDLESAVE")[1] == written
            p.stdin.close()

        with worker(tmp, minimum=16384, stride=16384) as p:
            result, hit = generate(p, edited)
            assert hit == 20480, hit
            assert call(p, "FLUSH")[2] == [1, 0, 20480, 0]
            call(p, "DROP")
            assert call(p, original)[1] == 22138
            p.stdin.close()

    with tempfile.TemporaryDirectory() as empty, worker(empty, minimum=16384, stride=16384) as p:
        expected, hit = generate(p, edited)
        assert hit == 0 and result == expected
        # A real fork at 18,673 shares the earlier 16K point. Prefer it to
        # a fresh 20K tail on the fork, without adding a third manifest.
        sibling = edited.copy()
        sibling[18673] += 1
        assert call(p, sibling)[1] == 16384
        assert call(p, "FLUSH")[2][3] == 0
        assert len(list(Path(empty).rglob("16384-*.idx"))) == 1
        assert len(list(Path(empty).rglob("20480-*.idx"))) <= 1
        call(p, "DROP")
        sibling[18673] += 1
        assert call(p, sibling)[1] == 16384
        p.stdin.close()
    print("Aligned restart, full anchor, shared pages and greedy parity passed")


if __name__ == "__main__":
    main()
