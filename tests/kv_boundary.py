"""Real Metal replay across 128 Ki tokens, using an isolated ~3 GiB SSD cache."""
import json
import os
import subprocess
import tempfile

from page_store import call, root, tokens
from ssd_guard import require_ssd, ssd_env


def generate(proc, ids):
    print("S 16 0 0 1 0 -1", *ids, file=proc.stdin, flush=True)
    output = []
    for line in proc.stdout:
        if line.startswith("ERR "):
            raise RuntimeError(line)
        if line.startswith("TOK "):
            output.append(int(line.split()[1]))
        if line.startswith("DONE "):
            assert len(output) == 16
            info = json.loads(line[5:])
            print("prompt", len(ids), "DONE", info, flush=True)
            return output, info["cached_tokens"]
    raise RuntimeError("worker exited")


def main():
    require_ssd("128K KV boundary SSD test (~3 GiB writes)")
    prompt = (tokens * 8)[:131071]
    assert len(prompt) == 131071
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
        [root / "qwen4_turbo", "--agent", "--max-seq", "524288", "--persist"],
        env=ssd_env(os.environ, tmp, Q4_CACHE_MIN="16384",
                    Q4_CACHE_STRIDE="16384", Q4_CACHE_MAX_GB="6"),
        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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
            proc.stdin.close()


if __name__ == "__main__":
    main()
