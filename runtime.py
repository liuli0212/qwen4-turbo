"""Single Metal owner, bounded request admission and cooperative token scheduling."""

from array import array
from write_monitor import WriteMonitor
from collections import deque
from pathlib import Path
import ctypes
import json
import os
import select
import signal
import struct
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parent
LIMIT = 524288


def secondary_limit():
    # KV pages grow on demand. Keep the smaller default on low-memory hosts.
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        ram = 0
    default = 327680 if ram >= 128 * 2**30 else (262144 if ram >= 96 * 2**30 else 32768)
    return min(LIMIT, max(32768, int(os.environ.get("Q4_SECONDARY_LIMIT", default))))


CAPACITY = (LIMIT, secondary_limit(), 16384)
CLOCK = time.monotonic


class Job:
    def __init__(self, ids, budget, visual, temperature):
        self.length = len(ids)
        self.priority = "normal"
        self.task = "chat"
        self.transient = False
        self.need = len(ids) + budget
        self.visual = visual
        self.greedy = temperature == 0
        self.start = self.queued = CLOCK()
        self.slot = None
        self.pin_mask = 0
        self.cached = None
        self.cancelled = self.stopped = False
        self.anchor = 0
        self.first = None
        self.trace = None
        self.slices = 0
        self.generated = 0
        self.decode_ms = 0.0
        self.decode_tokens = 0
        self.wait = 0

    def write_frame(self, pipe, prompt, output, remaining, sampling, images, force_patches=False):
        # Mirror the native header order. BASE excludes replayed output,
        # while ANCHOR identifies a checkpoint shared across tool repairs.
        fields = []
        if self.transient:
            fields.append("TRANSIENT")
        if output:
            fields.append(f"BASE {self.length}")
        if self.anchor:
            fields.append(f"ANCHOR {self.anchor}")
        if self.slot is not None:
            fields.append(f"R {self.slot}")
        elif self.pin_mask:
            fields.append(f"PIN {self.pin_mask}")
        count = len(prompt) + len(output)
        fields.append(f"S {remaining} 1 {sampling} @{count}\n")
        pipe.write(" ".join(fields).encode())
        pipe.write(prompt)
        if output:
            pipe.write(output)
        pipe.write(struct.pack("<II", VISION_MAGIC, len(images)))
        for key, gh, gw, payload in images:
            if payload is None or isinstance(payload, (bytes, bytearray)):
                pipe.write(struct.pack("<QIIII", key, 1, gh, gw, VISION_FLAG_META))
            elif output and not force_patches:
                pipe.write(struct.pack("<QIIII", key, 1, gh, gw, VISION_FLAG_META))
            else:
                pipe.write(struct.pack("<QIIII", key, 1, gh, gw, VISION_FLAG_UINT8))
                pipe.write(memoryview(payload).cast("B"))
        pipe.flush()
        return count

    def cache_result(self, restored, errors):
        if self.cached:
            return "ssd" if restored else "ram"
        if self.transient:
            return "transient"
        if errors:
            return "store_error"
        candidates = self.trace.row.get("ssd_candidates")
        if candidates is None:
            return "ram_miss"
        return "prefix_mismatch" if candidates else "no_candidate"

    def record_slice(self, done, emitted, perf, input_count, before, after):
        _, cached, ttft, decode, accepted, mem = done.split()
        # Each slice emits one prefill token before starting its decode timer.
        if emitted > 1:
            self.decode_tokens += emitted - 1
            self.decode_ms += float(decode)
        first_slice = self.cached is None
        if first_slice:
            self.cached = int(cached)
        if self.trace:
            # STORE replaces all counters together at each DONE.
            def delta(key):
                return max(0, after.get(key, 0) - before.get(key, 0))

            restored, errors = delta("restored_tokens"), delta("errors")
            self.trace.segment(
                perf, ttft, decode, emitted, mem, is_resume=input_count > self.length,
                ssd_written=delta("written_bytes"), ssd_restored=restored, ssd_errors=errors,
            )
            if first_slice and self.trace.jobs[0] is self:
                self.trace.row["cache_result"] = self.cache_result(restored, errors)
        print(
            f"prompt={input_count} cached={cached} ttft_ms={ttft} decode_ms={decode} "
            f"accepted={accepted} GB={mem} slot={self.slot}",
            flush=True,
        )
        return float(mem)

    def summary(self):
        return dict(
            prompt=self.length,
            priority=self.priority, task=self.task, transient=self.transient,
            cached=self.cached or 0,
            generated=self.generated,
            decode_tokens=self.decode_tokens,
            decode_ms=round(self.decode_ms, 3),
            decode_tps=round(self.decode_tokens * 1000 / self.decode_ms, 2) if self.decode_ms > 0 else None,
            slot=self.slot,
            slices=self.slices,
            queue_ms=round(self.wait * 1000),
            first_ms=round((self.first - self.start) * 1000) if self.first else None,
            total_ms=round((CLOCK() - self.start) * 1000),
            cancelled=self.cancelled,
            stopped=self.stopped,
        )


class Queue:
    """A suspended continuation reserves its slot. Pin held slots for new requests."""

    def __init__(self):
        self.cv = threading.Condition()
        self.active = None
        self.waiting = []
        self.next = None
        self.yields = 0

    def eligible(self, candidate, held):
        if candidate.slot is not None:
            return True
        return any(s not in held and candidate.need <= CAPACITY[s] for s in range(len(CAPACITY)))

    def choose(self, extra=None):
        held = {j.slot for j in self.waiting if j.slot is not None}
        if extra is not None:
            held.add(extra)

        def rank(job):
            # Age out both boosts. Time already spent waiting still counts
            # while newer short requests arrive. Resume uses its own clock.
            cost = 0 if job.generated else min(4, job.length / 2048)
            bias = {"foreground": 0, "normal": 2, "background": 7}[job.priority]
            return job.queued + cost + bias

        ready = [j for j in self.waiting if self.eligible(j, held)]
        return min(ready, key=rank, default=None)

    def acquire(self, job, pulse, resume=False):
        with self.cv:
            if resume:
                assert self.active is job
                self.active = None
                self.yields += 1
                self.cv.notify_all()
            job.queued = CLOCK()
            self.waiting.append(job)
            try:
                while (
                    self.active is not None or (self.next or self.choose()) is not job
                ):
                    if self.cv.wait(2):
                        continue
                    self.cv.release()
                    try:
                        pulse()
                    finally:
                        self.cv.acquire()
                self.next = None
                self.waiting.remove(job)
                held = {j.slot for j in self.waiting if j.slot is not None}
                job.pin_mask = 0 if job.slot is not None else sum(1 << s for s in held)
                self.active = job
                job.wait += CLOCK() - job.queued
                job.slices += 1
            except BaseException:
                if self.next is job:
                    self.next = None
                if job in self.waiting:
                    self.waiting.remove(job)
                self.cv.notify_all()
                raise

    def yield_to_waiter(self, job, slot, elapsed=1.0):
        with self.cv:
            if not self.waiting or self.active is not job:
                return False
            other = self.choose(slot)
            if other is None:
                return False
            # Bound the time a foreground turn yields to a background
            # summary. A waiting summary still advances one GPU chunk after
            # at most a 5 s foreground quantum (plus the in-flight chunk).
            if other.priority == "background" and job.priority != "background":
                minimum = 5.0 if job.priority == "foreground" else 2.0
            elif job.priority == "background" and other.priority != "background":
                minimum = 0.25
            elif not other.slices and other.length <= 1024:
                minimum = 0.10 if job.generated and job.slices == 1 else 0.25
            elif job.priority == "normal" and other.priority == "foreground":
                minimum = 0.25
            else:
                minimum = 1.0
            if elapsed < minimum:
                return False
            self.next = other
            return True

    def release(self, job):
        with self.cv:
            if self.active is job:
                self.active = None
                self.cv.notify_all()


def pressure():
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    fn = ctypes.CDLL(None).sysctlbyname
    if fn(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(level),
        ctypes.byref(size),
        None,
        0,
    ):
        return 1
    return level.value


VISION_MAGIC = 0x56345132  # "2Q4V"
VISION_FLAG_META = 0
VISION_FLAG_UINT8 = 1
MAX_VISION_PATCHES = 32768


def decode_image_u8(raw):
    """Validate and decode inline PNG/JPEG/WebP bytes to single-frame uint8 patches."""
    import io
    import math
    import numpy as np
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 25000000 or max(image.size) > 100 * min(image.size):
                raise ValueError("Unsupported dimensions")
            image = ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, OSError) as e:
        raise ValueError("Invalid image") from e
    w, h = image.size
    scale = math.sqrt(min(1048576, max(65536, w * h)) / (w * h))
    gw, gh = [2 * max(1, round(d * scale / 32)) for d in (w, h)]
    if max(gw, gh) > 512:
        raise ValueError("Image patch budget exceeded")
    px = np.asarray(
        image.resize((gw * 16, gh * 16), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    patches = np.ascontiguousarray(
        px.reshape(gh // 2, 2, 16, gw // 2, 2, 16, 3).transpose(0, 3, 1, 4, 2, 5, 6),
        dtype=np.uint8,
    )
    return gh, gw, patches


class AgentRequestError(ValueError):
    """Per-request error returned cleanly by the native engine without corrupting the stream."""


class SlotMemory:
    """Monotonic ages for residency, independent of global model idle time.

    Updates and snapshots are serialized by the worker queue condition.
    """
    def __init__(self):
        self.timeout = max(0, int(os.getenv("Q4_SLOT_IDLE_SECONDS", "1800")))
        self.reclaimed = self.deferred = self.released_bytes = 0
        self.reset()

    def reset(self):
        self.report = {}
        self.used = {}
        self.retry = {}

    def update(self, report, generated):
        self.report = report
        occupied = {s["slot"] for s in report["slots"] if s["tokens"] or s["snapshots"]}
        self.used = {i: t for i, t in self.used.items() if i in occupied}
        selected = report["active_slot"]
        if generated and selected in occupied:
            self.used[selected] = CLOCK()
            self.retry.pop(selected, None)

    def candidate(self, now):
        selected = self.report.get("active_slot")
        if not self.timeout or selected not in range(len(CAPACITY)):
            return None
        eligible = (i for i, last in self.used.items()
                    if i < len(CAPACITY) and i != selected and now - last >= self.timeout
                    and now >= self.retry.get(i, 0))
        return min(eligible, key=self.used.get, default=None)

    def snapshot(self):
        now = CLOCK()
        slots = [dict(s, idle_seconds=int(now - self.used[s["slot"]])
                      if s["slot"] in self.used else None)
                 for s in self.report.get("slots", [])]
        return dict(self.report, slots=slots,
                    kv_bytes=sum(s["kv_bytes"] for s in slots),
                    snapshot_bytes=sum(s["snapshot_bytes"] for s in slots),
                    reclaimed=self.reclaimed, deferred=self.deferred,
                    released_bytes=self.released_bytes)


class Worker:
    def __init__(self, encoder):
        self.encoder = encoder
        self.encoding = threading.Lock()
        self.queue = Queue()
        self.admit = threading.BoundedSemaphore(16)
        self.background = threading.BoundedSemaphore(14)
        self.proc = None
        self.used = CLOCK()
        self.slot_memory = SlotMemory()
        self.last_trim = 0
        self.mem = 0
        self.store = {}
        self.recent = deque(maxlen=40)
        self.errors = self.stops = self.completed = self.cancels = self.trims = (
            self.invalid_calls
        ) = 0
        self.cache = Path(
            os.environ.get("Q4_CACHE_DIR") or Path.home() / ".cache/qwen4-turbo/pages"
        )
        self.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Never chmod a pre-existing user-supplied cache root.
        if not os.environ.get("Q4_CACHE_DIR"):
            self.cache.chmod(0o700)
        self.cold_int8 = os.getenv("Q4_IDLE_INT8", "0") == "1"
        state = (self.cache / ".monitor" if os.getenv("Q4_CACHE_DIR") else
                 Path.home() / ".local/state/qwen4-turbo")
        self.monitor = WriteMonitor(state)
        self.enabled = os.getenv("Q4_PERSIST","1") != "0"
        self.minimum = min(LIMIT, max(256, int(os.getenv("Q4_CACHE_MIN","16384"))))
        self.stride = min(65536, max(1, int(os.getenv("Q4_CACHE_STRIDE","16384"))))
        self.idle_stride = min(65536, max(1, int(os.getenv("Q4_IDLE_STRIDE","4096"))))
        self.last_save = self.retry_save = 0
        self.save_after = max(5, int(os.getenv("Q4_SAVE_SECONDS", "300")))
        self.trim_gib = max(1, float(os.getenv("Q4_TRIM_GIB", "64")))
        self.trim_after = max(5, int(os.getenv("Q4_TRIM_SECONDS", "1800")))
        self.unload_after = max(
            self.trim_after + 1, int(os.getenv("Q4_UNLOAD_SECONDS", "7200"))
        )

    def info(self, details=True):
        writes = self.monitor.summary() if details else None
        disk = 0
        if details:
            for path in self.cache.glob("v*-*/*"):
                try:
                    if path.suffix in (".idx", ".kv", ".state", ".tmp"):
                        disk += path.stat().st_size
                except OSError:
                    continue
        with self.queue.cv:
            running = self.queue.active
            proc = self.proc
            return dict(
                loaded=proc is not None and proc.poll() is None,
                active=isinstance(running, Job),
                queued=len(self.queue.waiting),
                active_priority=running.priority if isinstance(running, Job) else None,
                queued_by_priority={k:sum(job.priority==k for job in self.queue.waiting)
                                    for k in ("foreground","normal","background")},
                slot_limits=list(CAPACITY),
                yields=self.queue.yields,
                completed=self.completed,
                stopped=self.stops,
                disk_gib=round(disk / 2**30, 2) if details else None,
                cancelled=self.cancels,
                errors=self.errors,
                invalid_calls=self.invalid_calls,
                trims=self.trims,
                footprint_gib=self.mem,
                memory=self.slot_memory.snapshot(),
                store=self.store,
                writes=writes,
                policy=dict(persist=self.enabled, minimum=self.minimum,
                            stride=self.stride, idle_stride=self.idle_stride,
                            slot_idle_seconds=self.slot_memory.timeout,
                            save_seconds=self.save_after, trim_seconds=self.trim_after,
                            trim_gib=self.trim_gib, unload_seconds=self.unload_after),
                recent=list(self.recent),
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
        self.mem = 0
        with self.queue.cv:
            self.slot_memory.reset()
        with self.encoding:
            self.encoder.clear()

    def lines(self, pulse, check=None):
        data = b""
        memory = None
        last = beat = CLOCK()
        while CLOCK() - last < 1200:
            if check:
                check()
            if CLOCK() - beat >= 4:
                pulse()
                beat = CLOCK()
            fd = self.proc.stdout
            if not select.select([fd], [], [], 0.2)[0]:
                continue
            chunk = os.read(fd.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Metal worker exited")
            *lines, data = (data + chunk).split(b"\n")
            for raw in lines:
                line = raw.decode()
                if line.startswith("MEMORY "):
                    memory = json.loads(line[7:])
                elif line.startswith("STORE "):
                    enabled, written, restored, errors = map(int, line.split()[1:])
                    self.store = dict(
                        enabled=bool(enabled),
                        written_bytes=written,
                        restored_tokens=restored,
                        errors=errors,
                    )
                else:
                    if memory is not None and line.startswith(("DONE ", "IDLE ")):
                        with self.queue.cv:
                            generated = line.startswith("DONE ")
                            self.slot_memory.update(memory, generated)
                            owner = self.queue.active
                            if generated and isinstance(owner, Job) and owner.trace:
                                owner.trace.row["slot_memory"] = memory
                    yield line
            last = CLOCK()
        raise RuntimeError("Metal worker timed out")

    def start(self, pulse):
        if self.proc and self.proc.poll() is None:
            return
        if self.proc:
            self.stop()
        env = dict(os.environ, Q4_PERF_STATS="1", Q4_SLOT_METRICS="1")
        env["Q4_SECONDARY_LIMIT"] = str(CAPACITY[1])
        if self.enabled:
            env["Q4_CACHE_DIR"] = str(self.cache)
            env["Q4_CACHE_MIN"] = str(self.minimum)
            env["Q4_CACHE_STRIDE"] = str(self.stride)
            env["Q4_IDLE_STRIDE"] = str(self.idle_stride)
            env["Q4_WRITE_LEDGER"] = str(self.monitor.root)
        else:
            env.pop("Q4_CACHE_DIR", None)
        self.store = {}
        self.proc = subprocess.Popen(
            [ROOT / "qwen4_turbo", "--agent", "--max-seq", str(LIMIT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        for line in self.lines(pulse):
            if line == "READY":
                return

    def interrupt(self, *, pause=False, stopped=False):
        if self.proc and self.proc.poll() is None:
            sig = signal.SIGUSR2 if pause else signal.SIGUSR1
            self.proc.send_signal(signal.SIGURG if stopped else sig)

    def _run_slice(self, job, prompt, output, n, pulse, sampling, images, force_patches=False):
        """Yield one native frame's tokens and return whether it was paused."""
        cold = bool(job.trace) and (not self.proc or self.proc.poll() is not None)
        started_load = CLOCK() if cold else 0.0
        self.start(pulse)
        if cold:
            job.trace.add_load_ms((CLOCK() - started_load) * 1000.0)
        perf = None
        prev_store = self.store
        slice_tokens = 0
        input_count = job.write_frame(
            self.proc.stdin, prompt, output, n - len(output), sampling, images,
            force_patches=force_patches,
        )
        paused = False
        started = CLOCK()

        def check():
            nonlocal paused
            if job.cancelled or job.stopped or paused or job.visual or not job.greedy:
                return
            elapsed = CLOCK() - started
            if job.slot is None or elapsed < 0.10:
                return
            if self.queue.yield_to_waiter(job, job.slot, elapsed):
                paused = True
                self.interrupt(pause=True)

        def heartbeat():
            # A lost client must not kill unrelated suspended requests.
            if job.cancelled or job.stopped:
                return
            try:
                pulse()
            except OSError:
                job.cancelled = True
                self.interrupt()

        for line in self.lines(heartbeat, check):
            if line.startswith("ERR "):
                raise AgentRequestError(line[4:])
            elif line.startswith("SLOT "):
                job.slot = int(line.split()[1])
            elif line.startswith("CANDIDATES ") and job.trace and job.slices == 1:
                job.trace.row.setdefault("ssd_candidates", int(line.split()[1]))
            elif line.startswith("PERF1 "):
                perf = line.split()[1:]
            elif line.startswith("TOK "):
                slice_tokens += 1
                if job.first is None:
                    job.first = CLOCK()
                    if job.trace:
                        job.trace.first_token(job)
                if job.cancelled or job.stopped:
                    continue
                output.append(int(line[4:]))
                job.generated += 1
                yield output[-1]
            elif line.startswith("DONE "):
                self.mem = job.record_slice(
                    line, slice_tokens, perf, input_count, prev_store, self.store
                )
                return paused

    def generate(
        self, job, ids, n, pulse, temp=0.0, top_p=1.0, top_k=0, seed=None, images=()
    ):
        try:
            self.queue.acquire(job, pulse)
        except OSError:
            job.cancelled = True
            with self.queue.cv:
                self.cancels += 1
            raise
        output = array("i")
        try:
            # Pack a long prompt once. On resume the native reader still sees
            # one contiguous token stream, with the emitted suffix after it.
            prompt = array("i", ids)
            sampling = f"{temp:.6g} {top_p:.6g} {top_k} {-1 if seed is None else seed}"
            force_patches = False
            retried_missing = False
            while True:
                prev_slot = job.slot
                try:
                    paused = yield from self._run_slice(
                        job, prompt, output, n, pulse, sampling, images,
                        force_patches=force_patches,
                    )
                except AgentRequestError as exc:
                    if (
                        str(exc) == "MISSING_IMAGE_DATA"
                        and not retried_missing
                        and not output
                        and any(isinstance(p, (bytes, bytearray)) for _, _, _, p in images)
                    ):
                        job.slot = prev_slot
                        retried_missing = True
                        materialized = []
                        for key, gh, gw, p in images:
                            if isinstance(p, (bytes, bytearray)):
                                m_gh, m_gw, arr = decode_image_u8(p)
                                if (m_gh, m_gw) != (gh, gw):
                                    raise ValueError("Image dimensions changed")
                                materialized.append((key, gh, gw, arr))
                            else:
                                materialized.append((key, gh, gw, p))
                        images = materialized
                        force_patches = True
                        continue
                    raise
                force_patches = False
                if (
                    not paused
                    or job.cancelled or job.stopped
                    or len(output) >= n
                    or (output and output[-1] in (248044, 248046))
                ):
                    break
                # Resume from the exact emitted tokens. The last bonus token has
                # not yet entered the recurrent state, so it must be re-fed.
                try:
                    self.queue.acquire(job, pulse, resume=True)
                except OSError:
                    job.cancelled = True
                    break
            if not job.cancelled:
                self.completed += 1
                self.stops += int(job.stopped)
        except AgentRequestError:
            # Native engine rejected the request cleanly; keep the 35B process alive.
            raise
        except BaseException:
            # Only the current owner can invalidate the native byte stream.
            if self.queue.active is job:
                self.stop()
            self.errors += 1
            raise
        finally:
            self.used = CLOCK()
            if job.cancelled:
                self.cancels += 1
            self.recent.append(job.summary())
            self.queue.release(job)

    def drain(self, job, gen, *, stopped=False):
        if gen.gi_frame is None:
            return
        job.stopped = stopped
        job.cancelled = not stopped
        if self.queue.active is job:
            self.interrupt(stopped=stopped)
        for _ in gen:
            pass

    def _idle_command(self):
        """Choose one action in priority order while the queue is locked."""
        if not self.proc:
            return None
        now = CLOCK()
        elapsed = now - self.used
        level = pressure()
        can_trim = self.last_trim < self.used
        if level >= 4 and elapsed > 15:
            return "EVICT"
        if level >= 2 and elapsed > 10 and can_trim:
            return "DROP"
        if elapsed >= self.unload_after:
            return "UNLOAD"
        if can_trim and elapsed >= self.trim_after and self.mem > self.trim_gib:
            return "PACK" if self.cold_int8 else "TRIM"
        if (elapsed >= self.save_after and self.last_save < self.used
                and now >= self.retry_save and self.store.get("enabled")):
            return "IDLESAVE"
        if elapsed >= 5:
            slot = self.slot_memory.candidate(now)
            if slot is not None:
                return f"RECLAIM {slot}"
        return None

    def maintenance(self, cmd=None):
        # Decide and reserve under the same lock. An incoming job can neither
        # invalidate the idle decision nor take the stream before we claim it.
        with self.queue.cv:
            if self.queue.active or self.queue.waiting:
                return False
            if cmd is None:
                cmd = self._idle_command()
                if cmd is None:
                    return False
            slot = int(cmd.split()[1]) if cmd.startswith("RECLAIM ") else None
            if slot is not None and self.slot_memory.candidate(CLOCK()) != slot:
                return False
            self.queue.active = "maintenance"
        try:
            return self._perform_maintenance(cmd, slot)
        except Exception:
            self.errors += 1
            self.stop()
            return False
        finally:
            self.queue.release("maintenance")

    def _perform_maintenance(self, cmd, slot):
        if not self.proc:
            return cmd != "SAVE"
        if self.proc.poll() is not None:
            self.stop()
            return cmd != "SAVE"
        if cmd == "SAVE" and not self.store.get("enabled"):
            return False

        if slot is not None:
            prior = self.slot_memory.report["slots"][slot]
            released = prior["kv_bytes"] + prior["snapshot_bytes"]
        first = {"UNLOAD": "IDLESAVE", "EVICT": "FLUSH"}.get(cmd, cmd)
        trimming = cmd in ("PACK", "TRIM", "DROP")
        # Read the footprint again after Metal drains its autorelease pool.
        commands = [first, "FLUSH"] if trimming or slot is not None else [first]
        ok = True
        for instruction in commands:
            self.proc.stdin.write((instruction + "\n").encode())
            self.proc.stdin.flush()
            for line in self.lines(lambda: None):
                if line.startswith("ERR "):
                    return False
                if line.startswith("IDLE "):
                    _, footprint, success = line.split()
                    self.mem = float(footprint)
                    ok = ok and success == "1"
                    break

        if slot is not None:
            with self.queue.cv:
                if ok:
                    self.slot_memory.reclaimed += 1
                    self.slot_memory.released_bytes += released
                else:
                    self.slot_memory.deferred += 1
                    self.slot_memory.retry[slot] = CLOCK() + 300
            print(f"slot={slot} reclaim={ok} released_bytes={released if ok else 0}", flush=True)
            return ok
        if ok and first in ("SAVE", "IDLESAVE", "TRIM", "PACK"):
            self.last_save = CLOCK()
        if not ok:
            self.retry_save = CLOCK() + 60
        if trimming:
            self.last_trim = CLOCK()
            with self.encoding:
                self.encoder.clear()
            self.trims += 1
        if cmd in ("UNLOAD", "EVICT"):
            self.stop()
        return ok

    def unload_idle(self):
        while True:
            time.sleep(10)
            self.maintenance()
