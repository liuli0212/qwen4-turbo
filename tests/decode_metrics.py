"""Session accounting, stop boundaries and failure isolation without Metal."""
from pathlib import Path
import sys
from unittest.mock import Mock
from threading import Event, Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Job, Worker


def decoder():
    d = Mock(stopped=False)
    d.push.side_effect = lambda t: t
    d.flush.return_value = None
    return d


def fake_worker():
    w = Worker(Mock())
    w.client = Mock(capacity=3)
    w.client.open.side_effect = range(1, 10)
    w.client.close.return_value = dict(
        cached_tokens=10, decode_ms=50, prefill_ms=100, footprint_gib=33, store={})
    return w


def test_stop():
    w = fake_worker()
    job = Job(range(70000), 8)
    w.client.step.side_effect = [(False, []), (False, [1]), (True, [2, 3, 4])]
    d = decoder()

    def push(token):
        d.stopped = token == 3
        return token if token < 3 else None

    d.push.side_effect = push
    output = []
    assert w.generate(job, d, (), lambda: None, lambda x: output.append(x) if x else None) == "stop"
    assert output == [1, 2] and job.generated == 3 and job.emitted == 4
    assert job.decode_tokens == 3 and job.summary()["decode_tps"] == 60
    w.client.open.assert_called_once()
    w.client.close.assert_called_once_with(1, True)


def test_worker_loss():
    w = fake_worker()
    started, release = Event(), Event()
    fail = RuntimeError("truncated reply")

    def step(handle):
        if handle == 1:
            started.set()
            assert release.wait(5)
            return False, [42]
        if handle == 2:
            raise fail
        return True, [7]

    w.client.step.side_effect = step
    a, b = Job([1], 5), Job([2], 5)
    b.priority = "foreground"
    errors = []

    def consume(job):
        try:
            w.generate(job, decoder(), (), lambda: None, lambda _: None)
        except RuntimeError as exc:
            errors.append(str(exc))

    threads = [Thread(target=consume, args=(job,)) for job in (a, b)]
    threads[0].start()
    assert started.wait(5)
    threads[1].start()
    with w.queue.cv:
        assert w.queue.cv.wait_for(lambda: b in w.queue.waiting, 5)
    release.set()
    for t in threads:
        t.join(5)
    assert errors == ["Metal process lost"] * 2
    assert w.client.open.call_count == 2
    assert w.client.close.call_count == 0
    consume(Job([3], 1))
    assert w.completed == 1 and w.errors == 2


if __name__ == "__main__":
    test_stop()
    test_worker_loss()
    print("Stop truncation, accounting and process failure isolation passed")
