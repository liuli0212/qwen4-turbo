"""Compare uninterrupted and interleaved Metal execution without SSD writes."""
import os
from pathlib import Path
from native_session import NativeClient, AgentRequestError, Sampling

ROOT = Path(__file__).resolve().parents[1]
ids = list(map(int, (ROOT / "bench/prompts/code_python_1024.txt").read_text().split()))
cases = [
    (ids * 5, Sampling(temperature=0.7, top_k=20, top_p=0.95, seed=42)),
    ([111111, 122222] * 73, Sampling(temperature=0)),
    (ids[33:727], Sampling(temperature=0)),
]


def start():
    c = NativeClient()
    env = dict(os.environ, Q4_PERSIST="0", Q4_PERF_STATS="1")
    env.pop("Q4_CACHE_DIR", None)
    c.spawn(16384, env)
    assert c.capacity == 3
    return c


def run(groups):
    c = start()
    answers = [[] for _ in cases]
    try:
        for group in groups:
            live = {i: c.open(cases[i][0], 72, cases[i][1], eos=False) for i in group}
            if len(live) == 3:
                try:
                    c.open([42], 1, cases[0][1])
                    raise AssertionError("fourth session should be rejected")
                except AgentRequestError:
                    pass
            while live:
                for i, h in list(live.items()):
                    ended, tokens = c.step(h)
                    answers[i].extend(tokens)
                    if ended:
                        assert len(answers[i]) == 72
                        stats = c.close(h, True)
                        assert stats["perf"]["steps"] > 0
                        del live[i]
        a, b = [c.open([i], 5, cases[1][1], eos=False) for i in (42, 53)]
        c.step(a)
        for command in ("AUTO", "TRIM", "UNLOAD"):
            try:
                c.maintain(command)
                raise AssertionError("maintenance accepted with live sessions")
            except AgentRequestError:
                pass
        c.step(b)
        c.close(a, False)
        assert c.step(b)[1]
        c.close(b, False)
        result = c.maintain("AUTO")
        assert result["ok"] and result["action"] == "NONE" and not result["unload"]
        return answers
    finally:
        c.stop()


if __name__ == "__main__":
    ref = run([[0], [1], [2]])
    mixed = run([[0, 1, 2]])
    for i, answer in enumerate(ref):
        assert answer == mixed[i], (i, next(j for j in range(72) if answer[j] != mixed[i][j]))
    print("Seeded, greedy, prefill, slot protection and suspended abort passed")
