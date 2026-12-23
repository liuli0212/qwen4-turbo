"""Compare RAM resumes with SSD resumes across three incomplete indexer blocks."""
import json
import tempfile

from page_store import tokens, worker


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
            assert json.loads(payload)["errors"] == 0
        if tag in {"DONE", "IDLE"}:
            return output, json.loads(payload)
    raise RuntimeError("worker exited")


def check():
    with tempfile.TemporaryDirectory() as cache, worker(cache) as proc:
        try:
            prompts = [[166 + i] + tokens[1:4101 + i] for i in range(3)]
            expected = []
            for i, prompt in enumerate(prompts):
                _, info = run(proc, f"R {i} S 19 0 0 1 0 -1 " + " ".join(map(str, prompt)))
                assert not info["cached_tokens"]
            assert run(proc, "FLUSH")[1]["ok"]
            for mode in ("TRANSIENT ", ""):
                if not mode:
                    assert run(proc, "TRIM")[1]["ok"]
                for i, prompt in enumerate(prompts):
                    suffix = " ".join(map(str, prompt + [1054] * 29))
                    out, info = run(proc, f"{mode}R {i} S 32 0 0 1 0 -1 {suffix}")
                    assert info["cached_tokens"] == len(prompt) and len(out) == 32
                    if mode:
                        expected.append(out)
                    else:
                        assert out == expected[i]
            print("Three-slot indexer tails matched after SSD restore.")
        finally:
            proc.stdin.close()


if __name__ == "__main__":
    check()
