"""Exercise native policy decisions and the service's single maintenance owner."""
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import runtime


def worker():
    w = runtime.Worker(Mock())
    w.client = Mock()
    w.client.is_running.return_value = True
    return w


def reply(**changes):
    return dict(ok=True, trimmed=False, unload=False, footprint_gib=31, store={}) | changes


def test_native_policy():
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "idle_policy"
        subprocess.run(["clang++", "-std=c++20", ROOT / "tests/idle_policy.cpp", "-o", binary], check=True)
        subprocess.run([binary], check=True)


def test_idle_scheduler():
    w = worker()
    entered, release, unloaded = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def maintain(cmd):
        calls.append(cmd)
        assert threading.current_thread() is w.queue.thread
        if cmd == "AUTO":
            entered.set()
            assert release.wait(3)
            return reply(unload=True)
        return reply(trimmed=True)

    def stop():
        w.client.proc = None
        unloaded.set()

    w.client.maintain.side_effect = maintain
    w.client.stop.side_effect = stop
    w.queue.active = object()
    assert not w.maintenance("SAVE")
    w.queue.active = None
    w.queue.waiting.append(object())
    assert not w.maintenance("TRIM")
    w.queue.waiting.clear()
    with patch.object(runtime, "IDLE_POLL_SECONDS", 0.02):
        assert w.maintenance("TRIM")
        assert w.mem == 31 and w.trims == 1
        assert entered.wait(3)
        assert not w.maintenance("SAVE")
        release.set()
        assert unloaded.wait(3)
        with w.queue.cv:
            assert w.queue.cv.wait_for(lambda: not w.queue.maintenance, 1)
    assert calls == ["TRIM", "AUTO"]
    assert w.encoder.clear.call_count == 2 and w.mem == 0


def test_failure():
    w = worker()
    w.client.maintain.side_effect = [runtime.AgentRequestError("rejected"), reply(), RuntimeError()]
    assert not w.maintenance("FLUSH")
    assert not w.client.stop.called
    assert w.maintenance("FLUSH") and w.mem == 31
    assert not w.maintenance("FLUSH") and w.errors == 1
    w.client.stop.assert_called_once()


if __name__ == "__main__":
    test_native_policy()
    test_idle_scheduler()
    test_failure()
    print("Idle policy, retry, pressure, scheduler ownership, unload and failure isolation passed")
