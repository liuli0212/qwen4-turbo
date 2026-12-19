"""Require full agreement of twelve consecutive runs with the reference."""

from pathlib import Path
import subprocess, re

root = Path(__file__).resolve().parents[1]


def test_greedy():
    text = (root / "src/main.mm").read_text()
    prompt, ref = [
        list(map(int, re.findall("[0-9]+", text.split(key + " = {")[1].split("};")[0])))
        for key in ["prompt_ids", "ref_gen"]
    ]
    assert len(prompt) == 22 and len(ref) == 32
    cmd = [
        root / "qwen4_turbo",
        "--stream-ids",
        "--no-dflash",
        "--max-tokens",
        "32",
        "--no-eos",
    ]
    r = subprocess.run(
        cmd,
        input=(" ".join(map(str, prompt)) + "\n") * 12,
        capture_output=True,
        text=True,
        check=True,
        timeout=240,
    )
    out = [int(x) for x in re.findall("^TOK (\\d+)", r.stdout, re.M)]
    assert out == ref * 12
    print("All 12 runs matched all 32 reference tokens")


if __name__ == "__main__":
    test_greedy()
