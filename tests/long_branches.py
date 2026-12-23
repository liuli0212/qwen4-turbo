"""Exercise two independent conversations above 32K, then a short one.

Run in the Hermes Python environment on a Mac with local weights. No SSD
checkpoints or external actions. A first pass takes roughly 40 seconds.
"""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "bench/prompts/code_python_16384.txt").read_text().split()


def ids(tag, length):
    return [str(tag)] + (source * 3)[:length - 1]


a, b, title = ids(41, 33600), ids(42, 34912), ids(43, 32)
requests = [a, b, title, a, b, title]
env = dict(os.environ, Q4_SECONDARY_LIMIT="262144")
env.pop("Q4_CACHE_DIR", None)
proc = subprocess.run(
    [ROOT / "qwen4_turbo", "--agent", "--max-seq", "524288"], env=env,
    input="".join("4 0 " + " ".join(p) + "\n" for p in requests),
    text=True, capture_output=True, check=True, timeout=450,
)
hits, outputs, current, slots, timing = [], [], [], [], []
active = None
for line in proc.stdout.splitlines():
    if line.startswith("SLOT "):
        # Native selection and the final store report both emit SLOT.
        slot = int(line.split()[1])
        assert active is None or active == slot
        active = slot
    if line.startswith("TOK "):
        current.append(int(line.split()[1]))
    if line.startswith("DONE "):
        slots.append(active)
        active = None
        info = json.loads(line[5:])
        hits.append(info["cached_tokens"])
        timing.append(info["prefill_ms"])
        outputs.append(current)
        current = []
print("slots", slots, "hits", hits, "first token ms", timing)
assert slots == [0, 1, 2] * 2
assert hits == [0, 0, 0, len(a), len(b), len(title)]
assert all(len(o) == 4 for o in outputs) and outputs[:3] == outputs[3:]
