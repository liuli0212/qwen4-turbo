"""Test one watchdog cycle at a time without waiting or using Metal."""

from pathlib import Path
import os
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
from native_client import NativeClient
from config import WorkerConfig
from maintenance import IdlePolicy, SlotMemory


def run(elapsed, gib, level=1, cold=False, trimmed=False, busy=False, saved=False, slots=None, waiting=False):
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.client = NativeClient()
    worker.client.proc = object()
    worker.slot_memory = slots or SlotMemory(timeout=1800, slot_count=3)
    worker.mem = gib
    worker.used = 1000
    with patch.dict(os.environ, {"Q4_IDLE_INT8": str(int(cold))}, clear=True):
        cfg = WorkerConfig.from_env()
    worker.idle = IdlePolicy(cfg, last_trim=1010 if trimmed else 0, last_save=1010 if saved else 0)
    worker.store = {"enabled": True}
    worker.queue = runtime.Queue()
    if waiting:
        worker.queue.waiting.append(object())
    calls = []
    if busy:
        worker.queue.active = object()

    def execute(cmd, slot):
        assert worker.queue.active == "maintenance"
        calls.append(cmd)
        return True

    worker._perform_maintenance = execute
    with (
        patch.object(runtime, "CLOCK", return_value=worker.used + elapsed),
        patch.object(runtime, "pressure", return_value=level),
    ):
        assert worker.maintenance() == bool(calls)
    assert bool(worker.queue.active) == busy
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
    slots = SlotMemory(timeout=1800, slot_count=3)
    report = dict(active_slot=0, slots=[
        dict(slot=i, kv_bytes=128, snapshot_bytes=16, tokens=10, snapshots=1)
        for i in range(3)])
    slots.update(report, used_at=0)
    slots.update(dict(report, active_slot=1), used_at=1000)
    slots.update(dict(report, active_slot=1))
    assert slots.candidate(1799) is None and slots.candidate(1800) == 0
    assert run(801, 45, saved=True, slots=slots) == ["RECLAIM 0"]
    slots.timeout = 1000
    assert run(4, 45, saved=True, slots=slots) == []
    assert run(5, 45, saved=True, slots=slots) == ["RECLAIM 0"]
    slots.timeout = 1800
    assert run(801, 45, saved=True, slots=slots, waiting=True) == []
    assert run(801, 45, saved=True, slots=slots, busy=True) == []
    assert run(801, 45, saved=True, slots=slots, level=2) == ["DROP"]
    assert run(7201, 45, saved=True, slots=slots) == ["UNLOAD"]
    slots.timeout = 0
    assert slots.candidate(10000) is None
    slots.timeout = 1800
    slots.update(dict(report, active_slot=3))
    assert slots.candidate(10000) is None
    slots.update(dict(report, active_slot=1))
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.queue, worker.slot_memory = runtime.Queue(), slots
    worker.client = NativeClient()
    worker.client.proc, worker.used = Mock(), 1000
    worker.client.proc.poll.return_value = None
    worker.lines = Mock(side_effect=[
        ['IDLE {"footprint_gib":33,"ok":false}'],
        ['IDLE {"footprint_gib":33,"ok":true}'],
        ['IDLE {"footprint_gib":32,"ok":true}'],
        ['IDLE {"footprint_gib":31,"ok":true}'],
    ])
    with patch.object(runtime, "CLOCK", return_value=1801):
        assert not worker.maintenance("RECLAIM 1")
        assert not worker.maintenance("RECLAIM 0")
        assert slots.deferred == 1 and slots.candidate(2100) is None
    with patch.object(runtime, "CLOCK", return_value=2101):
        # A newly active request blocks even a previously eligible slot.
        worker.queue.active = object()
        assert not worker.maintenance("RECLAIM 0")
        worker.queue.active = None
        assert worker.maintenance("RECLAIM 0")
        assert slots.reclaimed == 1 and slots.released_bytes == 144
        assert worker.mem == 31
    slots.reset()
    assert slots.candidate(10000) is None and not slots.snapshot(2101)["slots"]
    print("Independent slot ages, stale selection, queue protection, retry and release passed")


def test_maintenance_failure():
    with patch.dict(os.environ, clear=True):
        idle = IdlePolicy(WorkerConfig.from_env())
    idle.record("IDLESAVE", False, 1500)
    assert idle.choose(1559, 1000, 1, 10, True) != "IDLESAVE"
    assert idle.choose(1560, 1000, 1, 10, True) == "IDLESAVE"

    worker = runtime.Worker.__new__(runtime.Worker)
    worker.queue = runtime.Queue()
    worker.client = NativeClient()
    worker.client.proc = Mock(poll=lambda: None)
    worker.idle = idle
    worker.stop = Mock()
    worker.lines = Mock(side_effect=[
        ["ERR rejected"], ['IDLE {"footprint_gib":10,"ok":true}'], [],
    ])
    worker.errors = 0
    assert not worker.maintenance("FLUSH")
    assert worker.queue.active is None and not worker.stop.called
    assert worker.maintenance("FLUSH") and worker.mem == 10
    assert not worker.maintenance("FLUSH")
    assert worker.errors == 1 and worker.queue.active is None
    worker.stop.assert_called_once()


if __name__ == "__main__":
    test_policy()
    test_slot_policy()
    test_maintenance_failure()
