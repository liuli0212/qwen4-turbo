"""Low-level IPC transport, binary vision framing and JSON control decoding for qwen4_turbo."""

from array import array
import json
import os
from pathlib import Path
import select
import struct
import subprocess

ROOT = Path(__file__).resolve().parent

VISION_MAGIC = 0x56345132  # "2Q4V"
VISION_FLAG_META = 0
VISION_FLAG_UINT8 = 1


class AgentRequestError(ValueError):
    """A rejected request leaves the native connection usable."""


def write_open(pipe, ids, budget, sampling, images=(), *, transient=False, anchor=0, eos=True):
    seed = -1 if sampling.seed is None else sampling.seed
    header = (f"OPEN {int(transient)} {anchor} {budget} {int(eos)} "
              f"{sampling.temperature:.9g} {sampling.top_p:.9g} {sampling.top_k} {seed} @{len(ids)}\n")
    pipe.write(header.encode())
    pipe.write(array("i", ids))
    pipe.write(struct.pack("<II", VISION_MAGIC, len(images)))
    for key, gh, gw, payload in images:
        # Raw encoded bytes are retained locally for a possible cache miss.
        meta = payload is None or isinstance(payload, (bytes, bytearray))
        flag = VISION_FLAG_META if meta else VISION_FLAG_UINT8
        pipe.write(struct.pack("<QIIII", key, 1, gh, gw, flag))
        if not meta:
            pipe.write(memoryview(payload).cast("B"))
    pipe.flush()


class NativeClient:
    """Owns the native qwen4_turbo --agent child process and raw stdout line pipe."""

    __slots__ = ("binary", "proc", "capacity", "poller")

    def __init__(self, binary=None):
        self.binary = binary or (ROOT / "qwen4_turbo")
        self.proc = None
        self.capacity = 0

    def is_running(self):
        return self.proc is not None and self.proc.poll() is None

    def spawn(self, max_seq, env, *, persist=False):
        cmd = [self.binary, "--agent", "--max-seq", str(max_seq)]
        if persist:
            cmd.append("--persist")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )

        self.poller = select.poll()
        self.poller.register(self.proc.stdout, select.POLLIN)
        version, capacity, limit = self._receive(b"READY").split()
        if version != b"2" or int(limit) != max_seq or int(capacity) < 1:
            raise RuntimeError("Incompatible native engine")
        self.capacity = int(capacity)

    def stop(self):
        if self.proc:
            p, self.proc = self.proc, None
            try:
                p.stdin.close()
                p.wait(12)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()
                p.wait()
            p.stdout.close()

    def _receive(self, *expected):
        # Only one command is in flight. Poll again on partial replies as well.
        line = b""
        while not line.endswith(b"\n"):
            if not self.poller.poll(1200000):
                raise TimeoutError("Metal worker timed out")
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk or len(line) + len(chunk) > 1 << 20:
                raise RuntimeError("Incomplete or oversized Metal reply")
            line += chunk
        tag, _, data = line[:-1].partition(b" ")
        if tag == b"ERR":
            raise AgentRequestError(data.decode())
        if tag not in expected:
            raise RuntimeError(f"Unexpected Metal reply {tag[:32]!r}")
        return (tag, data) if len(expected) > 1 else data

    def command(self, command, *expected):
        self.proc.stdin.write((command + "\n").encode())
        self.proc.stdin.flush()
        return self._receive(*expected)

    def open(self, *args, **kwargs):
        write_open(self.proc.stdin, *args, **kwargs)
        return int(self._receive(b"OK"))

    def step(self, handle):
        tag, data = self.command(f"STEP {handle}", b"MORE", b"END")
        return tag == b"END", list(map(int, data.split()))

    def close(self, handle, finish):
        mode = "finish" if finish else "abort"
        return json.loads(self.command(f"CLOSE {handle} {mode}", b"CLOSED"))

    def maintain(self, instruction):
        return json.loads(self.command(f"MAINTAIN {instruction}", b"IDLE"))
