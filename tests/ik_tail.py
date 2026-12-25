"""Compare RAM resumes with SSD resumes across three incomplete indexer blocks."""
import json
import tempfile

from page_store import tokens, worker
from ssd_guard import require_ssd


def run(proc, command):
    print(command, file=proc.stdin, flush=True)
    output = []
    for line in proc.stdout:
        tag, _, payload = line.partition(" ")
        if tag == "ERR":
            raise RuntimeError(payload)
        if tag == "TOK":
            output.append(int(payload))
        if tag == "STORE":
            store = json.loads(payload)
            assert store["enabled"] and store["errors"] == 0
        if tag in {"DONE", "IDLE"}:
            return output, json.loads(payload), store["restored_tokens"]
    raise RuntimeError("worker exited")


def check():
    require_ssd("three-slot indexer tail restore")
    with tempfile.TemporaryDirectory() as cache, worker(cache) as proc:
        try:
            # Distinct first tokens route these independent jobs to separate slots.
            prompts = [[166 + i] + tokens[1:4101 + i] for i in range(3)]
            expected = []
            for prompt in prompts:
                _, info, _ = run(proc, "S 19 0 0 1 0 -1 " + " ".join(map(str, prompt)))
                assert not info["cached_tokens"]
            assert run(proc, "FLUSH")[1]["ok"]
            restored = 0
            for mode in ("TRANSIENT ", ""):
                if not mode:
                    assert run(proc, "TRIM")[1]["ok"]
                for i, prompt in enumerate(prompts):
                    suffix = " ".join(map(str, prompt + [1054] * 29))
                    out, info, total = run(proc, f"{mode}S 32 0 0 1 0 -1 {suffix}")
                    assert info["cached_tokens"] == len(prompt) and len(out) == 32
                    if mode:
                        expected.append(out)
                    else:
                        restored += len(prompt)
                        assert out == expected[i]
                    assert total == restored, (total, restored)
            print("Three-slot indexer tails matched after SSD restore.")
        finally:
            proc.stdin.close()


if __name__ == "__main__":
    check()
