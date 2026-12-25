"""Real Metal worker, isolated cache. Exercise idle trim, restart and bit rot."""

from pathlib import Path
import json, os, signal, subprocess, tempfile, time

from ssd_guard import require_ssd, ssd_env

root = Path(__file__).resolve().parents[1]
tokens = list(
    map(int, (root / "bench/prompts/code_python_16384.txt").read_text().split())
)


def worker(d, *, minimum=256, stride=1024):
    proc = subprocess.Popen(
        [root / "qwen4_turbo", "--agent", "--max-seq", "65536", "--persist"],
        text=True,
        stdin=-1,
        stdout=-1,
        env=ssd_env(
            os.environ,
            d,
            Q4_CACHE_MIN=str(minimum),
            Q4_CACHE_STRIDE=str(stride),
            Q4_CACHE_MAX_GB="1",
        ),
    )
    for line in proc.stdout:
        if line.strip() == "READY":
            return proc
    raise RuntimeError(proc.wait())


def call(p, ids, *, transient=False, pause=False):
    t = time.monotonic()
    if isinstance(ids, str):
        print(ids, file=p.stdin, flush=True)
    else:
        if transient:
            print("TRANSIENT", end=" ", file=p.stdin)
        print(1, 1, *ids, file=p.stdin, flush=True)
    token = None
    for line in p.stdout:
        if line.startswith("ERR "):
            raise RuntimeError(line)
        if line.startswith("STORE "):
            s = json.loads(line[6:])
            stats = [int(s["enabled"]), s["written_bytes"], s["restored_tokens"], s["errors"]]
        elif line.startswith("TOK "):
            if pause and token is None:
                p.send_signal(signal.SIGUSR2)
            token = int(line[4:])
        elif line.startswith(("DONE ", "IDLE ")):
            tag, payload = line.split(" ", 1)
            info = json.loads(payload)
            print(
                tag,
                ids.partition(" ")[0] if isinstance(ids, str) else len(ids),
                info,
                "store",
                stats,
                "seconds",
                round(time.monotonic() - t, 3),
                flush=True,
            )
            return token, info["cached_tokens"] if tag == "DONE" else stats[1], stats
    raise RuntimeError(p.wait())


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
            p.stdin.close()
        with worker(d) as p:
            x, c, stats = call(p, tokens[:9216])
            assert (x, c) == (b, 9216) and stats[2] == 9216
            p.stdin.close()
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
            prompt = " ".join(map(str, tokens[:12289]))
            _, c, failed = call(p, f"TRANSIENT JOB 7 S 256 0 0 1 0 -1 {prompt}", pause=True)
            assert c == 0 and failed[3] >= 2, failed
            _, c, _ = call(p, f"TRANSIENT JOB 8 HOLD 7 S 1 0 0 1 0 -1 {prompt}")
            assert c == 0, c
            _, c, _ = call(p, f"TRANSIENT JOB 7 S 1 0 0 1 0 -1 {prompt}")
            assert c == 12289, c
            _, written, _ = call(p, "TRIM")
            assert written == 0, written

            # A writable retry must retain its prompt anchor and repair the
            # checkpoint so the next worker can restore it without recomputing.
            x, c, stats = call(p, tokens[:9216])
            assert c == 0 and stats[3] > failed[3] and x is not None
            _, written, _ = call(p, "FLUSH")
            assert written > 0, written
            p.stdin.close()
        with worker(d) as p:
            t, c, stats = call(p, tokens[:9216])
            assert c == 9216 and t == x
            call(p, tokens)
            call(p, "FLUSH")
            assert (
                sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file())
                <= 1024**3
            )
            p.stdin.close()
        print(
            "Incremental persistence, quota, trim, restart, corruption recovery passed"
        )


if __name__ == "__main__":
    main()
