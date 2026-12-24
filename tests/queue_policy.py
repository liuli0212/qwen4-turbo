"""Check admission and time slices without a long prefill."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Sampling
from runtime import LIMIT, Job, Queue


def job(length, slot=None):
    request = Job(range(length), 16, False)
    request.slot = slot
    return request

q = Queue()
primary = job(131072, 0)
normal = job(5500)
short = job(34)
q.active = primary
q.waiting.append(normal)
assert not q.yield_to_waiter(primary, 0, 0.3)
q.waiting.append(short)
primary.slices = 1
assert not q.yield_to_waiter(primary, 0, 0.18)
primary.generated = 10
assert not q.yield_to_waiter(primary, 0, 0.09)
assert q.yield_to_waiter(primary, 0, 0.18)
q.next = None
primary.slices = 2
assert not q.yield_to_waiter(primary, 0, 0.18)
assert q.yield_to_waiter(primary, 0, 0.3)
assert q.next is short
q.next = None
short.slices = 1
assert not q.yield_to_waiter(primary, 0, 0.3)
assert q.yield_to_waiter(primary, 0, 1.0)


def can_start(candidate, held):
    # Rank the new job first so only capacity or reservations can block it.
    queue = Queue()
    queue.waiting = [candidate] + [job(1, slot) for slot in held]
    candidate.queued = 0
    for reserved in queue.waiting[1:]:
        reserved.queued = 100
    return queue.choose() is candidate


for held in (set(), {0}, {1}, {0, 1}, {1, 2}, {0, 2}):
    assert can_start(job(LIMIT - 16), held)
    assert not can_start(job(LIMIT - 15), held)  # output budget counts
    assert can_start(Job(range(400000), 32768, True), held)
assert not can_start(short, {0, 1, 2})

# A resumed request remains runnable with every slot reserved.
reserved = [job(10, i) for i in range(3)]
queue = Queue()
queue.waiting = [job(1), *reserved]
assert queue.choose() in reserved

# Verify PIN <mask> vs R <slot> frame header serialization
from array import array
import io

pipe = io.BytesIO()
new_job = Job(range(10), 16, True, Sampling(0, 1, 0))
new_job.pin_mask = 0b101
new_job.write_frame(pipe, array("i", range(10)), array("i"), 16, ())
header = pipe.getvalue().split(b"\n", 1)[0].decode()
assert header == "PIN 5 S 16 1 0 1 0 -1 @10", header

pipe = io.BytesIO()
resumed_job = Job(range(10), 16, False, Sampling(0, 1, 0))
resumed_job.slot = 1
resumed_job.pin_mask = 0b101  # R <slot> takes precedence over PIN on resume
resumed_job.write_frame(pipe, array("i", range(10)), array("i", [42]), 15, ())
header = pipe.getvalue().split(b"\n", 1)[0].decode()
assert header == "BASE 10 R 1 S 15 1 0 1 0 -1 @11", header

print("Interactive slice, fairness, output budget, unified visual admission and PIN/R framing passed")
