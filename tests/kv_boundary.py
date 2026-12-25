"""Real Metal replay across 128 Ki tokens, using an isolated ~3 GiB SSD cache."""
import os
import tempfile

from page_store import call, tokens
from ssd_guard import require_ssd, ssd_env


from native_session import Engine


def generate(proc, ids):
    output, info = proc.generate(ids, 16)
    assert len(output) == 16
    return output, info["cached_tokens"]


def main():
    require_ssd("128K KV boundary SSD test (~3 GiB writes)")
    prompt = (tokens * 8)[:131071]
    assert len(prompt) == 131071
    with tempfile.TemporaryDirectory() as tmp, Engine(limit=524288,
        env=ssd_env(os.environ, tmp, Q4_CACHE_MIN="16384",
                    Q4_CACHE_STRIDE="16384", Q4_CACHE_MAX_GB="6"),
    ) as proc:
        try:
            # The first decode crosses the boundary. Replay without a resize.
            expected, hit = generate(proc, prompt)
            assert hit == 0
            assert generate(proc, prompt) == (expected, len(prompt))
            assert call(proc, "FLUSH")[1] > 0
            suffix = prompt + [777] * 43
            reference, hit = generate(proc, suffix)
            assert hit == len(prompt)
            # The short suffix is below the write stride. Reload the old
            # prefix into a fresh bank sized for the whole, longer prompt.
            call(proc, "DROP")
            restored, hit = generate(proc, suffix)
            assert hit == len(prompt) and restored == reference
            stats = call(proc, "FLUSH")[2]
            assert stats[2] == len(prompt) and stats[3] == 0
            print("128 Ki decode, RAM rewind and SSD replay passed")
        finally:
            proc.stop()


if __name__ == "__main__":
    main()
