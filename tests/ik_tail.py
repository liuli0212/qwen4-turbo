"""Compare RAM resumes with SSD resumes across three incomplete indexer blocks."""
import tempfile

from page_store import tokens, worker
from ssd_guard import require_ssd


def run(proc, command, n=0, transient=False):
    if n:
        output, info = proc.generate(command, n, transient=transient)
    else:
        output, info = [], proc.maintain(command)
    store = info["store"]
    assert store["enabled"] and store["errors"] == 0
    return output, info, store["restored_tokens"]


def check():
    require_ssd("three-slot indexer tail restore")
    with tempfile.TemporaryDirectory() as cache, worker(cache) as proc:
        try:
            # Distinct first tokens route these independent jobs to separate slots.
            prompts = [[166 + i] + tokens[1:4101 + i] for i in range(3)]
            expected = []
            for prompt in prompts:
                _, info, _ = run(proc, prompt, 19)
                assert not info["cached_tokens"]
            assert run(proc, "FLUSH")[1]["ok"]
            restored = 0
            for mode in (True, False):
                if not mode:
                    assert run(proc, "TRIM")[1]["ok"]
                for i, prompt in enumerate(prompts):
                    out, info, total = run(proc, prompt + [1054] * 29, 32, transient=mode)
                    assert info["cached_tokens"] == len(prompt) and len(out) == 32
                    if mode:
                        expected.append(out)
                    else:
                        restored += len(prompt)
                        assert out == expected[i]
                    assert total == restored, (total, restored)
            print("Three-slot indexer tails matched after SSD restore.")
        finally:
            proc.stop()


if __name__ == "__main__":
    check()
