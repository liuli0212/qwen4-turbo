"""Test the live watchdog loop without waiting half an hour or using Metal."""

from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


def run(elapsed, gib, level=1, cold=False, trimmed=False, busy=False, saved=False):
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.proc = object()
    worker.mem = gib
    worker.used = 1000
    worker.trim_after = 1800
    worker.unload_after = 7200
    worker.save_after = 300
    worker.trim_gib = 64
    worker.retry_save = 0
    worker.store = {"enabled": True}
    worker.last_save = 1010 if saved else 0
    worker.cold_int8 = cold
    worker.last_trim = 1010 if trimmed else 0
    worker.queue = runtime.Queue()
    calls = []
    if busy:
        worker.queue.active = object()
    else:
        worker.maintenance = calls.append
    with (
        patch.object(runtime.time, "sleep", side_effect=[None, StopIteration()]),
        patch.object(runtime, "CLOCK", return_value=worker.used + elapsed),
        patch.object(runtime, "pressure", return_value=level),
    ):
        try:
            worker.unload_idle()
        except StopIteration:
            pass
    assert worker.proc is not None
    return calls


def test_policy():
    assert run(299, 45) == []
    assert run(300, 34) == ["IDLESAVE"]
    assert run(301, 45, saved=True) == []
    assert run(1801, 64, saved=True) == []
    assert run(1801, 65, saved=True) == ["TRIM"]
    assert run(1801, 65, cold=True) == ["PACK"]
    assert run(1801, 65, trimmed=True, saved=True) == []
    assert run(7200, 31, trimmed=True) == ["UNLOAD"]
    assert run(11, 31, level=2, cold=True) == ["DROP"]
    assert run(16, 31, level=4) == ["EVICT"]
    assert run(1801, 48, level=4, busy=True) == []
    assert run(301, 45, busy=True) == []
    print("Idle save, trim, compression, pressure, unload and busy guard passed")


if __name__ == "__main__":
    test_policy()
