"""Resume with a generated suffix, verify the original durable boundary."""

from page_store import call, tokens, worker
from pathlib import Path
from tempfile import TemporaryDirectory
from ssd_guard import require_ssd

require_ssd("stable_resume SSD persistence test")
with TemporaryDirectory() as tmp, worker(tmp) as proc:
    base = 3072
    # A partial frame is indistinguishable from a new input without BASE.
    frame = " ".join(map(str, tokens[: base + 1200]))
    call(proc, f"BASE {base} 1 1 {frame}")
    call(proc, "FLUSH")
    manifests = list(Path(tmp).rglob("*.idx"))
    assert len(manifests) == 1 and manifests[0].name.startswith(f"{base}-")
    original = call(proc, "SAVE")[1]
    call(proc, "TRIM")
    assert call(proc, tokens[:base])[1] == base
    assert call(proc, "FLUSH")[1] == original
    proc.stdin.close()
    print("Resumed frame retained the original input checkpoint")
