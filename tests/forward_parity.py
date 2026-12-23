"""Compare Metal schedules on identical prompts, optionally against an older binary."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "qwen4_turbo"


def generate(binary, mode, prompts):
    result = subprocess.run(
        [binary, "--stream-ids", "--max-seq", "8192", "--max-tokens", "16", "--no-eos"],
        env=dict(os.environ, Q4_CB_MODE=str(mode), Q4_CHUNK="4096"),
        input="".join(" ".join(ids) + "\n" for ids in prompts),
        text=True, stdout=subprocess.PIPE, timeout=180, check=True,
    )
    groups = result.stdout.split("DONE\n")
    assert len(groups) == len(prompts) + 1 and not groups[-1]
    outputs = [[int(line[4:]) for line in group.splitlines() if line.startswith("TOK ")]
               for group in groups[:-1]]
    assert all(len(output) == 16 for output in outputs)
    return outputs


def main():
    ids = (ROOT / "bench/prompts/code_python_16384.txt").read_text().split()
    # End a 16-row microbatch and a balanced 2049+2048 prefill chunk on EOS.
    # Include adjacent EOS and short remainders that depend on saved history.
    for i in (15, 31, 32, 2048):
        ids[i] = "248044"
    prompts = [ids[:n] for n in (1, 16, 17, 34, 112, 113, 4097)]
    reference = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else BINARY
    expected = generate(reference, 2, prompts)
    for mode in ([2] if reference != BINARY else []) + [0, 1, 3]:
        actual = generate(BINARY, mode, prompts)
        for prompt, a, b in zip(prompts, actual, expected):
            assert a == b, (mode, len(prompt), a, b)
        print(f"Q4_CB_MODE={mode} matched all {len(prompts)} prompts", flush=True)


if __name__ == "__main__":
    main()
