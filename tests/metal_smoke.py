"""Run with python3 tests/metal_smoke.py on the M4 Max with local weights."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BIN = str(ROOT / "qwen4_turbo")


def run(*args, stdin="", success=True):
    result = subprocess.run(args, input=stdin, text=True, capture_output=True, timeout=180)
    if (result.returncode == 0) != success:
        raise RuntimeError(result.stdout + result.stderr)
    return result


def main():
    check = run(BIN, "--verify")
    assert "Exact token match: 32 / 32" in check.stdout
    print("Reference passed")
    data = (ROOT / "bench/prompts/code_python_16384.txt").read_text().split()
    lengths = [1, 8, 16, 17, 22, 32, 64, 65, 4097, 17]
    prompts = "".join(" ".join(data[:n]) + "\n" for n in lengths)
    result = run(BIN, "--stream-ids", "--max-seq", "4105", "--max-tokens", "8",
                 "--no-eos", "--trace", stdin=prompts)
    groups = result.stdout.split("DONE\n")
    assert len(groups) == len(lengths) + 1
    for n, group in zip(lengths, groups):
        tokens = [int(line[4:]) for line in group.splitlines() if line.startswith("TOK ")]
        assert len(tokens) == 8 and all(0 <= tok < 248320 for tok in tokens)
        assert f"step 1 ctx={n if n <= 4096 else 2048} " in group
    print("Cache, chunk and generation boundaries passed")
    invalid = run(BIN, "--stream-ids", stdin="-1\n", success=False)
    assert "Token outside vocabulary" in invalid.stderr
    assert "TOK " not in invalid.stdout
    # A complete request with an invalid id must not kill the agent stream.
    resumed = run(BIN, "--agent", "--max-seq", "4096", stdin="1 0 248320\nJOB 2 S invalid\n1 0 1 2 3\n")
    assert "ERR Token outside vocabulary" in resumed.stdout
    assert "ERR Expected sampling params" in resumed.stdout
    # A malformed JOB frame must not prevent the next short request from starting.
    assert "STARTED" in resumed.stdout.split("ERR Expected sampling params")[-1]
    assert resumed.stdout.count("TOK ") == 1 and resumed.stdout.count("DONE ") == 1
    print("Invalid IDs rejected, agent recovered")
    cli = run(sys.executable, str(ROOT / "qwen4_cli.py"), "-i", "--max-tokens", "32",
              stdin="请简单介绍一下你自己。\nWhat is 2+2?\n/exit\n")
    assert cli.stderr.count("[qwen4-turbo] prompt=") == 2
    assert "�" not in cli.stdout and cli.stdout.strip()
    print("Resident CLI passed")
    print(cli.stdout)


if __name__ == "__main__":
    main()
