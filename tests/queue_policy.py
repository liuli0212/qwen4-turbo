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
with patch("runtime.CAPACITY", (524288, 262144, 16384)):
    assert q.eligible(secondary, {0})
    assert not q.eligible(secondary, {0, 1})
    assert q.eligible(short, {0, 1})
    assert short.available_slot({0}) == 2
    short.preferred = 1
    assert short.available_slot({0}) == 1
    assert short.available_slot({0, 1}) == 2
    assert short.available_slot({0, 1, 2}) is None
    assert not q.eligible(job(262144), {0})  # output budget also counts
    secondary.visual = True
    assert not q.eligible(secondary, {0})

with patch("runtime.CAPACITY", (524288, 327680, 16384)):
    for length in (237613, 294912):
        assert q.eligible(Job(range(length), 32768, False, 0), {0})
    assert not q.eligible(Job(range(294913), 32768, False, 0), {0})
    assert not q.eligible(Job(range(500), 32768, False, 0), {0, 1})
    assert q.eligible(Job(range(500), 256, False, 0), {0, 1})

print("Interactive slice, fairness, output budget and reservations passed")
