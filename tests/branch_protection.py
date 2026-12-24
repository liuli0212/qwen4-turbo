"""Private Metal test for read-only SSD restore and in-RAM rewind."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from page_store import call, tokens, worker
from ssd_guard import require_ssd


def generate(p, ids, n, temporary=False):
    flag = "TRANSIENT " if temporary else ""
    print(f"{flag}S {n} 0 0 1 0 -1", *ids, file=p.stdin, flush=True)
    output = []
    for line in p.stdout:
        if line.startswith("ERR "):
            raise RuntimeError(line)
        if line.startswith("TOK "):
            output.append(int(line.split()[1]))
        if line.startswith("DONE "):
            assert len(output) == n
            return output, json.loads(line[5:])["cached_tokens"]
    raise RuntimeError("worker exited")


def files(d):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in Path(d).rglob("*") if p.is_file()}


require_ssd("branch_protection SSD persistence test")
with TemporaryDirectory() as tmp, worker(tmp) as p:
    try:
        base = tokens[:2048]
        output, _ = generate(p, base, 24)
        parent = base + output[:-1]  # bonus token isn't committed
        saved = call(p, "FLUSH")[1]
        assert saved > 0
        before = files(tmp)
        follow = parent + [234, 235]
        # Greedy Metal prefill and incremental decode need not be bitwise
        # identical. Compare to an uninterrupted decode with the same split.
        control, cached = generate(p, follow, 8)
        assert cached == len(parent)
        review = parent + [123] * 1100
        _, cached = generate(p, review, 5200, True)
        assert cached == len(parent)
        for action in ("IDLESAVE", "SAVE", "FLUSH"):
            assert call(p, action)[1] == saved
        assert files(tmp) == before
        # More than 12 rolling checkpoints. Rewind to the committed end,
        # not the SSD prompt and not a partial speculative block.
        answer, cached = generate(p, follow, 8)
        assert cached == len(parent)
        assert answer == control
        assert call(p, "FLUSH")[2][2] == 0
        call(p, "DROP")
        expected, cached = generate(p, follow, 8, True)
        assert cached == len(base)
        call(p, "DROP")
        before = files(tmp)
        # Cold RAM. Restore the existing SSD prompt, append enough new
        # input to exceed the write stride, and force a maintenance save.
        _, cached = generate(p, base + [456] * 2300, 4, True)
        assert cached == len(base)
        assert call(p, "SAVE")[2][2] == 2 * len(base)
        assert files(tmp) == before
        again, cached = generate(p, follow, 8)
        print("SSD rewind", cached, "same prefill", again == expected, "vs decode", again == answer)
        assert cached == len(base)
        assert again == expected
        # Unknown agent, no classification. More continuations than a single
        # branch's budget of seven points, then a sibling of the last request.
        for i in range(10):
            previous = follow
            follow = previous + [100 + i] * 32
            generate(p, follow, 1)
        _, cached = generate(p, follow + [901], 2600)
        assert cached == len(follow)
        _, cached = generate(p, follow + [902], 1)
        assert cached == len(follow)
        print("RAM parent retained across 5200/2600 tokens, read-only SSD replay verified")
    finally:
        p.stdin.close()
