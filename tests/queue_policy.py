"""Check admission, concurrency reservations and time slices without a long prefill."""
from array import array
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Sampling
from runtime import LIMIT, MAX_CONCURRENT, Job, Queue


def job(length, suspended=False):
    request = Job(range(length), 16, False)
    request.suspended = suspended
    return request


q = Queue()
primary = job(131072)
normal = job(5500)
short = job(34)
q.active = primary
q.waiting.append(normal)
assert not q.yield_to_waiter(primary, 0.3)
q.waiting.append(short)
primary.slices = 1
assert not q.yield_to_waiter(primary, 0.18)
primary.generated = 10
assert not q.yield_to_waiter(primary, 0.09)
assert q.yield_to_waiter(primary, 0.18)
q.next = None
primary.slices = 2
assert not q.yield_to_waiter(primary, 0.18)
assert q.yield_to_waiter(primary, 0.3)
assert q.next is short
q.next = None
short.slices = 1
assert not q.yield_to_waiter(primary, 0.3)
assert q.yield_to_waiter(primary, 1.0)


def can_start(candidate, suspended_count):
    # Rank the new job first so only concurrency capacity can block it.
    queue = Queue()
    queue.waiting = [candidate] + [job(1, suspended=True) for _ in range(suspended_count)]
    candidate.queued = 0
    for reserved in queue.waiting[1:]:
        reserved.queued = 100
    return queue.choose() is candidate


for held_count in range(MAX_CONCURRENT):
    assert can_start(job(LIMIT - 16), held_count)
    assert not can_start(job(LIMIT - 15), held_count)  # output budget counts
    assert can_start(Job(range(400000), 32768, True), held_count)
assert not can_start(short, MAX_CONCURRENT)

# Suspended requests remain runnable when all concurrency slots are reserved.
reserved = [job(10, suspended=True) for _ in range(MAX_CONCURRENT)]
queue = Queue()
queue.waiting = [job(1), *reserved]
assert queue.choose() in reserved

# Acquire computes held_ids strictly from other suspended jobs in the queue.
queue = Queue()
a, b, c = job(10, suspended=True), job(10, suspended=True), job(10)
a.queued = b.queued = c.queued + 100
queue.waiting = [a, b]
queue.acquire(c, lambda: None)
assert c.held_ids == (a.id, b.id) and not c.suspended
assert queue.suspended_ids() == (a.id, b.id)
queue.waiting.remove(a)
queue.release(c)
queue.acquire(c, lambda: None)
assert c.held_ids == (b.id,)

# Verify JOB <id> [HOLD <id1,id2>] frame header serialization.
pipe = io.BytesIO()
new_job = Job(range(10), 16, True, Sampling(0, 1, 0))
new_job.id = 7
new_job.held_ids = (3, 5)
new_job.write_frame(pipe, array("i", range(10)), array("i"), 16, ())
header = pipe.getvalue().split(b"\n", 1)[0].decode()
assert header == "JOB 7 HOLD 3,5 S 16 1 0 1 0 -1 @10", header

pipe = io.BytesIO()
resumed_job = Job(range(10), 16, False, Sampling(0, 1, 0))
resumed_job.id = 3
resumed_job.held_ids = ()
resumed_job.write_frame(pipe, array("i", range(10)), array("i", [42]), 15, ())
header = pipe.getvalue().split(b"\n", 1)[0].decode()
assert header == "BASE 10 JOB 3 S 15 1 0 1 0 -1 @11", header

print("Interactive slice, fairness, output budget, concurrency reservations and JOB/HOLD framing passed")
