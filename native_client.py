"""Low-level IPC transport, binary vision framing and JSON control decoding for qwen4_turbo."""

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


def write_agent_frame(
    pipe,
    *,
    transient,
    base_length,
    anchor,
    job_id,
    held_ids,
    remaining,
    sampling,
    prompt,
    output,
    images,
):
    """Write one binary request header, token payload and 2Q4V vision bundle."""
    # Mirror the native header order. BASE excludes replayed output,
    # while ANCHOR identifies a checkpoint shared across tool repairs.
    # JOB identifies this request for in-place resume; HOLD lists other
    # suspended requests whose native cache state must not be evicted.
    fields = []
    if transient:
        fields.append("TRANSIENT")
    if output:
        fields.append(f"BASE {base_length}")
    if anchor:
        fields.append(f"ANCHOR {anchor}")
    if job_id:
        fields.append(f"JOB {job_id}")
    if held_ids:
        fields.append("HOLD " + ",".join(str(i) for i in held_ids))
    count = len(prompt) + len(output)
    fields.append(f"S {remaining} 1 {sampling} @{count}\n")
    pipe.write(" ".join(fields).encode())
    pipe.write(prompt)
    if output:
        pipe.write(output)
    pipe.write(struct.pack("<II", VISION_MAGIC, len(images)))
    for key, gh, gw, payload in images:
        # Raw encoded bytes are retained locally for a possible cache miss.
        meta = output or payload is None or isinstance(payload, (bytes, bytearray))
        flag = VISION_FLAG_META if meta else VISION_FLAG_UINT8
        pipe.write(struct.pack("<QIIII", key, 1, gh, gw, flag))
        if not meta:
            pipe.write(memoryview(payload).cast("B"))
    pipe.flush()
    return count


def parse_store_frame(raw):
    data = json.loads(raw)
    return dict(
        enabled=bool(data["enabled"]),
        written_bytes=int(data["written_bytes"]),
        restored_tokens=int(data["restored_tokens"]),
        errors=int(data["errors"]),
    )


def parse_perf_frame(raw):
    # PERF is optional. A damaged frame must not prevent reading DONE.
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def parse_done_frame(raw):
    return json.loads(raw)


def parse_idle_frame(raw):
    data = json.loads(raw)
    footprint = data["footprint_gib"]
    return (0.0 if footprint is None else float(footprint)), bool(data["ok"])


class NativeClient:
    """Owns the native qwen4_turbo --agent child process and raw stdout line pipe."""

    __slots__ = ("binary", "proc")

    def __init__(self, binary=None):
        self.binary = binary or (ROOT / "qwen4_turbo")
        self.proc = None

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

    def interrupt(self, sig):
        if self.is_running():
            self.proc.send_signal(sig)

    def send_command(self, instruction):
        self.proc.stdin.write((instruction + "\n").encode())
        self.proc.stdin.flush()

    def read_lines(self, clock, pulse, check=None):
        data = b""
        last = beat = clock()
        fd = self.proc.stdout
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
        while clock() - last < 1200:
            if check:
                check()
            if clock() - beat >= 4:
                pulse()
                beat = clock()
            if not poller.poll(200):
                continue
            chunk = os.read(fd.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Metal worker exited")
            *lines, data = (data + chunk).split(b"\n")
            for raw in lines:
                yield raw.decode()
            last = clock()
        raise RuntimeError("Metal worker timed out")
