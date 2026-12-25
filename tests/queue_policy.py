"""Check session capacity, priority, fairness and binary OPEN framing."""
from io import BytesIO
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Sampling
from native_client import write_open
from runtime import Job, Queue


def job(priority="normal", handle=None):
    j = Job(range(10), 16, Sampling(0, 1, 0))
    j.priority, j.handle, j.queued = priority, handle, 0
    return j


q = Queue()
a, b, c, d = job("foreground", 1), job("normal", 2), job("background", 3), job("foreground")
q.active, q.waiting = a, [b]
assert q.choose(3, 0.3) is a
assert q.choose(3, 0.5) is b
q.waiting = [c]
assert q.choose(3, 4.99) is a
assert q.choose(3, 5) is c
q.waiting = [b, c, d]
assert q.choose(3, 1) is b  # fourth job cannot open yet
q.active, q.waiting = b, [c, d]
assert q.choose(3, 0) is d
q.active, q.waiting = c, [job("background", 2), job("background")]
assert q.choose(3, 6).handle == 2
q.waiting.append(d)
assert q.choose(3, 0) is d

pipe = BytesIO()
write_open(pipe, a.ids, a.budget, a.sampling, transient=True, anchor=4)
header, body = pipe.getvalue().split(b"\n", 1)
assert header == b"OPEN 1 4 16 1 0 1 0 -1 @10"
assert len(body) == 10 * 4 + 8
print("Session capacity, fairness, interactive reservation and OPEN passed")
