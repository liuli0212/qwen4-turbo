"""Real standalone GC in private sparse-file fixtures. No model or production cache."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

BINARY = Path(__file__).resolve().parents[1] / "qwen4_turbo"
MIB = 1 << 20


def scan(root, preview=False, **settings):
    env = dict(os.environ, Q4_CACHE_DIR=str(root), Q4_CACHE_STALE_SECONDS="604800",
               Q4_CACHE_MAX_GB="1")
    env.update(settings)
    cmd = "--cache-gc-dry-run" if preview else "--cache-gc"
    r = subprocess.run([BINARY, cmd], env=env, capture_output=True, text=True, check=True)
    assert not r.stdout and r.stderr.startswith("SSD_GC "), r
    return json.loads(r.stderr.removeprefix("SSD_GC "))


def namespace(root, name, version=8):
    d = root / f"v{version}-{name * 64}"
    d.mkdir()
    (d / ".lock").touch()
    return d


def blob(d, name, size, ext="kv"):
    f = d / (name * 64 + "." + ext)
    with f.open("wb") as stream:
        stream.truncate(size * MIB)
    return f


def checkpoint(d, name, timestamp, pages, state):
    pos = 1024 * len(pages)
    f = d / f"{pos}-{name * 64}.idx"
    old = d.name.startswith("v7-")
    data = struct.pack("<4sIII", b"QGP4" if old else b"QGP5", pos, 42, len(pages))
    if not old:
        data += struct.pack("<I", 0)
    data += bytes.fromhex(state.stem) + bytes(4 * pos)
    data += b"".join(bytes.fromhex(page.stem) for page in pages)
    f.write_bytes(data + hashlib.sha256(data).digest())
    os.utime(f, (timestamp, timestamp))
    return f


def snapshot(root):
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")}


def quota(root):
    now = int(time.time())
    a, b, locked = namespace(root, "a", 7), namespace(root, "b"), namespace(root, "c")
    shared = blob(a, "1", 240)
    only = blob(a, "2", 170)
    first_state = blob(a, "3", 10, "state")
    first = checkpoint(a, "1", now-100, [shared, only], first_state)
    second = checkpoint(a, "2", now-5, [shared], blob(a, "4", 10, "state"))
    third = checkpoint(b, "3", now-50, [blob(b, "5", 380)], blob(b, "6", 10, "state"))
    active = blob(locked, "a", 320)
    orphan = blob(b, "7", 2)
    with (locked / ".lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = snapshot(root)
        dry = scan(root, preview=True)
        assert dry["planned_files"] == 4 and dry["dry_run"] and snapshot(root) == before
        real = scan(root)
        assert not real["dry_run"] and real["evicted_indexes"] == 1
        assert real["orphan_files"] == 1 and real["locked_dirs"] == 1
        assert real["deleted_bytes"] == dry["planned_bytes"] == 182*MIB + before[first][0]
        assert real["before_bytes"] > 1024*MIB >= real["after_bytes"]
        assert all(p.exists() for p in [second, shared, third, active])
        assert all(not p.exists() for p in [first, first_state, only, orphan])
        assert scan(root)["deleted_bytes"] == 0
        # A second round evicts an older QGP5 index ahead of the last QGP4 point.
        blob(locked, "b", 160)
        assert scan(root)["evicted_indexes"] == 1
        assert not third.exists() and second.exists() and shared.exists()
    print("Global byte budget, shared references, QGP4/QGP5 LRU, locked bytes and preview passed")


def guard(root):
    unsafe, broken = namespace(root, "b"), namespace(root, "c")
    blob(unsafe, "c", 550)
    (unsafe / "notes").write_text("not a cache file")
    bad = checkpoint(broken, "f", 100, [blob(broken, "a", 510)], blob(broken, "5", 2, "state"))
    with bad.open("r+b") as f:
        f.write(b"bad!")
    linked = namespace(root, "d")
    (linked / ("a"*64 + ".kv")).symlink_to(bad)
    hard = namespace(root, "e")
    os.link(unsafe / "notes", hard / ("b"*64 + ".kv"))
    before = snapshot(root)
    s = scan(root)
    assert s["unsafe_dirs"] == 3 and s["invalid_dirs"] == 1 and s["over_bytes"] > 0, s
    assert s["deleted_files"] == 0 and snapshot(root) == before
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert scan(root)["busy"] == 1
    finally:
        os.close(fd)
    print("Unsafe, corrupt, locked root and unresolved overage passed")


def expiry(root):
    d = namespace(root, "a")
    blob(d, "1", 2)
    for path in [*d.iterdir(), d]:
        os.utime(path, (100, 100))
    assert scan(root, Q4_CACHE_STALE_SECONDS="0")["expired_dirs"] == 0
    assert scan(root)["expired_dirs"] == 1 and not d.exists()
    print("Expiration and explicit disable passed")


if __name__ == "__main__":
    for test in (quota, guard, expiry):
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
