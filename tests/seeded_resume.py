"""Recreate the same small prefix extension in independent Metal workers."""

import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def replay():
    ids = (ROOT / "bench/prompts/code_python_1024.txt").read_text().split()
    # The 79-token suffix contains microbatches where an expert has nine
    # routes. This used to put a random token on a different arithmetic path.
    requests = [(177, 12, 0.8, 42), (256, 64, 0.7, 0),
                (256, 64, 0.7, 0), (256, 32, 0, 0)]
    text = "".join(f"S {n} 0 {temp} 0.9 20 {seed} " + " ".join(ids[:length]) + "\n"
                   for length, n, temp, seed in requests)
    env = os.environ.copy()
    env.pop("Q4_CACHE_DIR", None)
    result = subprocess.run([ROOT / "qwen4_turbo", "--agent", "--max-seq", "8192"],
                            env=env, input=text, capture_output=True, text=True,
                            timeout=90, check=True)
    outputs = []
    tokens = []
    hits = []
    for line in result.stdout.splitlines():
        if line.startswith("TOK "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            hits.append(json.loads(line[5:])["cached_tokens"])
            outputs.append(tokens)
            tokens = []
    assert hits == [0, 177, 256, 256], hits
    assert [len(t) for t in outputs] == [r[1] for r in requests]
    assert outputs[1] == outputs[2]
    return outputs


if __name__ == "__main__":
    reference = replay()
    for _ in range(2):
        assert replay() == reference
    print("Seed 0, sampled and greedy continuations agree across three workers")
