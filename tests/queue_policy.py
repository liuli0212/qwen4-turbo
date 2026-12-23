"""Check admission and time slices without a long prefill."""
from pathlib import Path
import sys
import os
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Job, Queue, secondary_limit

with patch.dict(os.environ, clear=True):
    for gib, expected in [(64, 32768), (96, 262144), (128, 327680)]:
        with patch("runtime.os.sysconf", side_effect=[gib * 65536, 16384]):
            assert secondary_limit() == expected
    with patch("runtime.os.sysconf", side_effect=OSError):
        assert secondary_limit() == 32768
with patch.dict(os.environ, Q4_SECONDARY_LIMIT="65536"):
    assert secondary_limit() == 65536
with patch.dict(os.environ, Q4_SECONDARY_LIMIT="1234567"):
    assert secondary_limit() == 524288
with patch.dict(os.environ, Q4_SECONDARY_LIMIT="64"):
    assert secondary_limit() == 32768

def job(length, slot=None):
    request = Job(range(length), 16, False, 0)
    request.slot = slot
    return request

q = Queue()
primary = job(131072, 0)
normal = job(5500)
short = job(34)
secondary = job(160000)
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


with patch("runtime.CAPACITY", (524288, 262144, 16384)):
    assert can_start(secondary, {0})
    assert not can_start(secondary, {0, 1})
    assert can_start(short, {0, 1})
    assert not can_start(short, {0, 1, 2})
    assert not can_start(job(262144), {0})  # output budget also counts
    # Visual jobs now follow unified 3-slot admission (not blocked by a suspended slot if another fits)
    secondary.visual = True
    assert can_start(secondary, {0})
    assert not can_start(secondary, {0, 1})

with patch("runtime.CAPACITY", (524288, 327680, 16384)):
    for length in (237613, 294912):
        assert can_start(Job(range(length), 32768, False, 0), {0})
    assert not can_start(Job(range(294913), 32768, False, 0), {0})
    assert not can_start(Job(range(500), 32768, False, 0), {0, 1})
    assert can_start(Job(range(500), 256, False, 0), {0, 1})

# A resumed request remains runnable with every slot reserved.
reserved = [job(10, i) for i in range(3)]
queue = Queue()
queue.waiting = [job(1), *reserved]
assert queue.choose() in reserved

# Verify PIN <mask> vs R <slot> frame header serialization
from array import array
import io

pipe = io.BytesIO()
new_job = Job(range(10), 16, True, 0)
new_job.pin_mask = 0b101
new_job.write_frame(pipe, array("i", range(10)), array("i"), 16, "0 1 0 -1", ())
header = pipe.getvalue().split(b"\n", 1)[0].decode()
assert header == "PIN 5 S 16 1 0 1 0 -1 @10", header

pipe = io.BytesIO()
resumed_job = Job(range(10), 16, False, 0)
resumed_job.slot = 1
resumed_job.pin_mask = 0b101  # R <slot> takes precedence over PIN on resume
resumed_job.write_frame(pipe, array("i", range(10)), array("i", [42]), 15, "0 1 0 -1", ())
header = pipe.getvalue().split(b"\n", 1)[0].decode()
assert header == "BASE 10 R 1 S 15 1 0 1 0 -1 @11", header

print("Interactive slice, fairness, output budget, unified visual admission and PIN/R framing passed")
