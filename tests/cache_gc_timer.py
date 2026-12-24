"""Run the API watchdog without loading weights or listening on a port."""
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Worker


class EndTick(Exception):
    pass


def cycle(cache, **overrides):
    settings = dict(Q4_CACHE_DIR=str(cache), Q4_CACHE_GC_SECONDS="10", Q4_CACHE_STALE_SECONDS="1")
    settings.update(overrides)
    with patch.dict(os.environ, settings, clear=True):
        worker = Worker(None)
        with patch("runtime.CLOCK", return_value=100) as now, patch("runtime.time") as clock:
            def tick(seconds):
                if now.return_value >= 110:
                    raise EndTick
                now.return_value += seconds

            clock.sleep.side_effect = tick
            try:
                worker.unload_idle()
            except EndTick:
                pass
        assert worker.client.proc is None


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    d = root / ("v8-" + "a" * 64)
    d.mkdir()
    (d / ".lock").touch()
    (d / ("a" * 64 + ".kv")).write_bytes(b"abc")
    for path in [*d.iterdir(), d]:
        os.utime(path, (100, 100))
    cycle(root)
    cycle(root, Q4_PERSIST="0")
    cycle(root, Q4_PERSIST="1", Q4_CACHE_GC_SECONDS="0")
    assert d.exists()
    cycle(root, Q4_PERSIST="1")
    assert not d.exists()
    print("Periodic GC default-off, interval disable, persistence disable and opt-in passed")
