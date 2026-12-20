"""Check binary resume payloads and decode clocks without loading weights."""
from array import array
from io import BytesIO
from itertools import count
from pathlib import Path
import struct
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Job, Worker


def test_slices():
    ids = [8, 12, 45] * 70000
    job = Job(ids, 8, False, 0)
    pipe = BytesIO()
    worker = object.__new__(Worker)
    worker.proc = Mock(stdin=pipe)
    worker.start = Mock()
    worker.interrupt = Mock()
    worker.queue = Mock()
    worker.queue.yield_to_waiter.side_effect = [True, True]
    worker.completed = worker.stops = worker.cancels = worker.errors = 0
    worker.recent = []

    segments = [([1, 2, 3], 10), ([4], 0), ([5, 6, 7, 8], 40)]
    before = []

    def lines(heartbeat, check):
        chunk, elapsed = segments[len(before)]
        pipe.seek(0)
        reserve = "BASE 210000 R 0 " if before else ""
        prefix = ids + [t for previous in before for t in previous]
        n = job.need - len(prefix)
        assert pipe.readline() == f"{reserve}S {n} 1 0 1 0 -1 @{len(prefix)}\n".encode()
        assert pipe.read(4 * len(prefix)) == array("i", prefix).tobytes()
        assert pipe.read() == struct.pack("<II", 0x56345131, 0)
        pipe.seek(0)
        pipe.truncate()
        before.append(chunk)
        yield "SLOT 0"
        for t in chunk:
            yield f"TOK {t}"
        if len(before) < len(segments):
            check()
        yield f"DONE 0 100 {elapsed} 2.0 33.0"

    worker.lines = lines
    with patch("runtime.CLOCK", side_effect=count()):
        assert list(worker.generate(job, ids, 8, lambda: None)) == list(range(1, 9))
    r = worker.recent[-1]
    assert worker.interrupt.call_count == 2
    assert r["generated"] == 8 and r["decode_tokens"] == 5
    assert r["decode_ms"] == 50 and r["decode_tps"] == 100

    worker.lines = lambda *args: iter(["SLOT 0", "TOK 9", "DONE 0 100 0 0 33.0"])
    assert list(worker.generate(Job(ids, 1, False, 0), ids, 1, lambda: None)) == [9]
    assert worker.recent[-1]["decode_tps"] is None


if __name__ == "__main__":
    test_slices()
    print("Long prompt, binary resume, weighted decode speed and single-token reply passed")
