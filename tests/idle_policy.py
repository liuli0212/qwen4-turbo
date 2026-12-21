"""Test the live watchdog loop without waiting half an hour or using Metal."""

from pathlib import Path
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


def run(elapsed, gib, level=1, cold=False, trimmed=False, busy=False, saved=False, slots=None, waiting=False):
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.proc = object()
    worker.slot_memory = slots or runtime.SlotMemory()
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
    if waiting:
        worker.queue.waiting.append(object())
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


def test_slot_policy():
    slots = runtime.SlotMemory()
    slots.timeout = 1800
    report = dict(active_slot=0, slots=[
        dict(slot=i, kv_bytes=128, snapshot_bytes=16, tokens=10, snapshots=1)
        for i in range(3)])
    with patch.object(runtime, "CLOCK", return_value=0):
        slots.update(report, True)
    with patch.object(runtime, "CLOCK", return_value=1000):
        slots.update(dict(report, active_slot=1), True)
        slots.update(dict(report, active_slot=1), False)
    assert slots.candidate(1799) is None and slots.candidate(1800) == 0
    assert run(801, 45, saved=True, slots=slots) == ["RECLAIM 0"]
    assert run(801, 45, saved=True, slots=slots, waiting=True) == []
    assert run(801, 45, saved=True, slots=slots, busy=True) == []
    assert run(801, 45, saved=True, slots=slots, level=2) == ["DROP"]
    assert run(7201, 45, saved=True, slots=slots) == ["UNLOAD"]
    slots.timeout = 0
    assert slots.candidate(10000) is None
    slots.timeout = 1800
    slots.update(dict(report, active_slot=3), False)
    assert slots.candidate(10000) is None
    slots.update(dict(report, active_slot=1), False)
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.queue, worker.slot_memory = runtime.Queue(), slots
    worker.proc, worker.used = Mock(), 1000
    worker.proc.poll.return_value = None
    worker.queue.prefixes = {0: (1,), 1: (2,)}
    worker.lines = Mock(side_effect=[["IDLE 33 0"], ["IDLE 33 1"],
                                    ["IDLE 32 1"], ["IDLE 31 1"]])
    with patch.object(runtime, "CLOCK", return_value=1801):
        assert not worker.maintenance("RECLAIM 1")
        assert not worker.maintenance("RECLAIM 0")
        assert slots.deferred == 1 and slots.candidate(2100) is None
        assert len(worker.queue.prefixes) == 2
    with patch.object(runtime, "CLOCK", return_value=2101):
        worker._idle_guard = Mock()
        worker._idle_guard.spec = (999, 5)
        assert not worker.maintenance("RECLAIM 0")
        worker._idle_guard.spec = (1000, 5)
        assert worker.maintenance("RECLAIM 0")
        assert worker.queue.prefixes == {1: (2,)}
        assert slots.reclaimed == 1 and slots.released_bytes == 144
        assert worker.mem == 31
    slots.reset()
    assert slots.candidate(10000) is None and not slots.snapshot()["slots"]
    print("Independent slot ages, stale selection, queue protection, retry and release passed")


if __name__ == "__main__":
    test_policy()
    test_slot_policy()
