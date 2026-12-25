"""Recreate the same small prefix extension in independent Metal workers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replay():
    ids = (ROOT / "bench/prompts/code_python_1024.txt").read_text().split()
    # The 79-token suffix contains microbatches where an expert has nine
    # routes. This used to put a random token on a different arithmetic path.
    requests = [(177, 12, 0.8, 42), (256, 64, 0.7, 0),
                (256, 64, 0.7, 0), (256, 32, 0, 0)]
    from native_session import Engine, Sampling
    outputs, hits = [], []
    with Engine(limit=8192) as client:
        for length, n, temp, seed in requests:
            tokens, info = client.generate(list(map(int, ids[:length])), n, Sampling(temp, 0.9, 20, seed))
            hits.append(info["cached_tokens"])
            outputs.append(tokens)
    assert hits == [0, 177, 256, 256], hits
    assert [len(t) for t in outputs] == [r[1] for r in requests]
    assert outputs[1] == outputs[2]
    return outputs


if __name__ == "__main__":
    reference = replay()
    for _ in range(2):
        assert replay() == reference
    print("Seed 0, sampled and greedy continuations agree across three workers")
