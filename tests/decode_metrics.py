"""Check binary resume payloads and decode clocks without loading weights."""
from array import array
from io import BytesIO
from itertools import count
from pathlib import Path
import struct
import sys
from threading import Condition
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_client import NativeClient
from runtime import Job, Worker
from config import Sampling


def test_slices(repeats=70000, anchor=0, transient=False, sampling=Sampling()):
    ids = [8, 12, 45] * repeats
    job = Job(ids, 8, False, sampling)
    job.anchor = anchor
    job.transient = transient
    pipe = BytesIO()
    worker = object.__new__(Worker)
    worker.client = NativeClient()
    worker.client.proc = Mock(stdin=pipe)
    worker.store = {}
    worker.start = Mock()
    worker.interrupt = Mock()
    worker.queue = Mock(cv=Condition())
    worker.queue.yield_to_waiter.side_effect = [True, True]
    worker.completed = worker.stops = worker.cancels = worker.errors = 0
    worker.recent = []

    segments = [([1, 2, 3], 10), ([4], 0), ([5, 6, 7, 8], 40)]
    before = []

    def lines(heartbeat, check):
        chunk, elapsed = segments[len(before)]
        pipe.seek(0)
        reserve = f"ANCHOR {anchor} " if anchor else ""
        if before:
            reserve = f"BASE {len(ids)} {reserve}"
        if transient:
            reserve = "TRANSIENT " + reserve
        reserve = f"{reserve}JOB {job.id} "
        prefix = ids + [t for previous in before for t in previous]
        n = job.need - len(prefix)
        params = "0 1 0" if sampling.temperature == 0 else "0.6 0.95 20"
        assert pipe.readline() == f"{reserve}S {n} 1 {params} -1 @{len(prefix)}\n".encode()
        assert pipe.read(4 * len(prefix)) == array("i", prefix).tobytes()
        assert pipe.read() == struct.pack("<II", 0x56345132, 0)
        pipe.seek(0)
        pipe.truncate()
        before.append(chunk)
        yield "STARTED"
        for t in chunk:
            yield f"TOK {t}"
        if len(before) < len(segments):
            check()
        yield f'DONE {{"cached_tokens":0,"prefill_ms":100,"decode_ms":{elapsed},"avg_accept_len":2.0,"footprint_gib":33.0}}'

    worker.lines = lines
    with patch("runtime.CLOCK", side_effect=count()):
        assert list(worker.generate(job, ids, 8, lambda: None)) == list(range(1, 9))
    r = worker.recent[-1]
    assert worker.interrupt.call_count == 2
    assert r["generated"] == 8 and r["decode_tokens"] == 5
    assert r["decode_ms"] == 50 and r["decode_tps"] == 100

    worker.lines = lambda *args: iter(["STARTED", "TOK 9", 'DONE {"cached_tokens":0,"prefill_ms":100,"decode_ms":0,"avg_accept_len":0,"footprint_gib":33.0}'])
    assert list(worker.generate(Job(ids, 1, False), ids, 1, lambda: None)) == [9]
    assert worker.recent[-1]["decode_tps"] is None


if __name__ == "__main__":
    test_slices()
    test_slices(100, 280, transient=True)
    test_slices(20, sampling=Sampling(0, 1, 0))
    print("Long prompt, binary resume, weighted decode speed and single-token reply passed")
