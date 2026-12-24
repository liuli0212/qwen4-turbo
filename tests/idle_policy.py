"""Test one watchdog cycle at a time without waiting or using Metal."""

from pathlib import Path
import os
import sys
import threading
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
from native_client import NativeClient
from config import WorkerConfig
from maintenance import IdlePolicy


def run(elapsed, gib, level=1, cold=False, trimmed=False, busy=False, saved=False,
        slot_idle="1800", waiting=False):
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.client = NativeClient()
    worker.client.proc = object()
    worker.memory = {}
    worker.mem = gib
    worker.used = 1000
    env = {"Q4_IDLE_INT8": str(int(cold)), "Q4_SLOT_IDLE_SECONDS": str(slot_idle)}
    with patch.dict(os.environ, env, clear=True):
        cfg = WorkerConfig.from_env()
    worker.config = cfg
    worker.idle = IdlePolicy(cfg, last_trim=1010 if trimmed else 0, last_save=1010 if saved else 0)
    worker.store = {"enabled": True}
    worker.queue = runtime.Queue()
    if waiting:
        worker.queue.waiting.append(object())
    calls = []
    if busy:
        worker.queue.active = object()

    def execute(cmd):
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
    assert run(4, 45) == []
    assert run(5, 45) == ["RECLAIM"]
    assert run(5, 45, slot_idle="0") == []
    assert run(299, 45, slot_idle="0") == []
    assert run(300, 34) == ["IDLESAVE"]
    assert run(301, 45, saved=True, slot_idle="0") == []
    assert run(301, 45, saved=True) == ["RECLAIM"]
    assert run(1801, 64, saved=True, slot_idle="0") == []
    assert run(1801, 65, saved=True) == ["TRIM"]
    assert run(1801, 65, cold=True) == ["PACK"]
    assert run(1801, 65, trimmed=True, saved=True, slot_idle="0") == []
    assert run(7200, 31, trimmed=True) == ["UNLOAD"]
    assert run(11, 31, level=2, cold=True) == ["DROP"]
    assert run(16, 31, level=4) == ["EVICT"]
    assert run(1801, 48, level=4, busy=True) == []
    assert run(301, 45, busy=True) == []
    assert run(5, 45, waiting=True) == []
    print("Idle save, trim, compression, pressure, unload, reclaim and busy guard passed")


def test_reclaim_and_stop():
    with patch.dict(os.environ, {"Q4_SLOT_IDLE_SECONDS": "1800"}, clear=True):
        cfg = WorkerConfig.from_env()
    worker = runtime.Worker.__new__(runtime.Worker)
    worker.config = cfg
    worker.queue = runtime.Queue()
    worker.idle = IdlePolicy(cfg)
    worker.encoding = threading.Lock()
    worker.encoder = Mock()
    worker.memory = {"active_slot": 1, "reclaimed": 0, "released_bytes": 0}
    worker.mem = 33
    worker.used = 1000
    worker.client = NativeClient()
    worker.client.proc = Mock(poll=lambda: None)
    sent = []
    worker.lines = Mock(side_effect=[
        ['IDLE {"footprint_gib":33,"ok":false}'],
        [
            'MEMORY {"active_slot":1,"reclaimed":1,"released_bytes":144,"slots":[]}',
            'IDLE {"footprint_gib":32,"ok":true}',
        ],
        [
            'MEMORY {"active_slot":1,"reclaimed":1,"released_bytes":144,"slots":[]}',
            'IDLE {"footprint_gib":31,"ok":true}',
        ],
    ])

    with patch.object(NativeClient, "send_command", side_effect=sent.append):
        # Declined reclaim must not call FLUSH or poison IdlePolicy.retry_save.
        assert not worker.maintenance("RECLAIM")
        assert sent == ["RECLAIM 1800"]
        assert worker.idle.retry_save == 0

        # Successful reclaim flushes afterward and mirrors the engine's report.
        assert worker.maintenance("RECLAIM")
        assert sent == ["RECLAIM 1800", "RECLAIM 1800", "FLUSH"]
        assert worker.mem == 31
        assert worker.memory["reclaimed"] == 1 and worker.memory["released_bytes"] == 144

    # Stopping the native worker clears cached memory and resets suspended jobs.
    waiting = runtime.Job([1, 2, 3], 4, False)
    waiting.suspended = True
    worker.queue.waiting.append(waiting)
    with patch.object(NativeClient, "stop"):
        worker.stop()
    assert worker.mem == 0 and worker.memory == {}
    assert not waiting.suspended
    print("Native RECLAIM delegation, non-polluting failure and stop() state reset passed")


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
    test_reclaim_and_stop()
    test_maintenance_failure()
