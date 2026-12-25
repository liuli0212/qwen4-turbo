"""Real Metal worker, isolated cache. Exercise idle trim, restart and bit rot."""

from pathlib import Path
import os, tempfile
from native_session import Engine, GREEDY, counters
from ssd_guard import require_ssd, ssd_env

root = Path(__file__).resolve().parents[1]
tokens = list(
    map(int, (root / "bench/prompts/code_python_16384.txt").read_text().split())
)


def worker(d, *, minimum=256, stride=1024):
    return Engine(
        env=ssd_env(
            os.environ,
            d,
            Q4_CACHE_MIN=str(minimum),
            Q4_CACHE_STRIDE=str(stride),
            Q4_CACHE_MAX_GB="1",
        ),
    )

def call(p, ids, *, transient=False):
    if isinstance(ids, str):
        info = p.maintain(ids)
        return None, info["store"]["written_bytes"], counters(info)
    output, info = p.generate(ids, transient=transient)
    return output[0], info["cached_tokens"], counters(info)


def main():
    require_ssd("page_store SSD persistence test")
    with tempfile.TemporaryDirectory() as d:
        with worker(d) as p:
            a, c, _ = call(p, tokens[:8192])
            assert c == 0
            _, w, _ = call(p, "FLUSH")
            b, c, _ = call(p, tokens[:9216])
            assert c == 8192
            _, w2, _ = call(p, "FLUSH")
            assert 0 < w2 - w < w * 0.65
            assert len(list(Path(d).rglob("*.kv"))) == 9
            call(p, "TRIM")
            x, c, stats = call(p, tokens[:9216])
            assert (x, c) == (b, 9216) and stats[2] == 9216
        with worker(d) as p:
            x, c, stats = call(p, tokens[:9216])
            assert (x, c) == (b, 9216) and stats[2] == 9216
        # Damage a shared group so neither index can be used. Damage to
        # only the newest group is covered by balanced_cache.py.
        index = next(Path(d).rglob("8192-*.idx"))
        path = index.with_name(index.read_bytes()[-64:-32].hex() + ".kv")
        with path.open("r+b") as f:
            old = f.read(1)
            f.seek(0)
            f.write(bytes([old[0] ^ 1]))
        with worker(d) as p:
            # Both restore candidates fail after copying some pages. A read-only
            # retry must not stage new groups or repair the corrupted page.
            # Pause after fallback prefill. A second job with the same prompt
            # must not reuse the suspended job's slot, even on an exact match.
            prompt = tokens[:12289]
            h = p.open(prompt, 256, GREEDY, transient=True, eos=False)
            while not p.step(h)[1]:
                pass
            _, c, failed = call(p, prompt, transient=True)
            assert c == 0 and failed[3] >= 2, failed
            assert p.step(h)[1]
            assert p.close(h, False)["cached_tokens"] == 0
            _, written, _ = call(p, "TRIM")
            assert written == 0, written

            # A writable retry must retain its prompt anchor and repair the
            # checkpoint so the next worker can restore it without recomputing.
            x, c, stats = call(p, tokens[:9216])
            assert c == 0 and stats[3] > failed[3] and x is not None
            _, written, _ = call(p, "FLUSH")
            assert written > 0, written
        with worker(d) as p:
            t, c, stats = call(p, tokens[:9216])
            assert c == 9216 and t == x
            call(p, tokens)
            call(p, "FLUSH")
            assert (
                sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file())
                <= 1024**3
            )
        print(
            "Incremental persistence, quota, trim, restart, corruption recovery passed"
        )


if __name__ == "__main__":
    main()
