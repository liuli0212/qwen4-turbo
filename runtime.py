"""Single Metal owner, bounded request admission and cooperative token scheduling."""

from array import array
from collections import deque
import ctypes
import json
import os
import signal
import sys
import threading
import time

from config import LIMIT, WorkerConfig
from native_client import (
    NativeClient,
    parse_done_frame,
    parse_idle_frame,
    parse_store_frame,
    write_agent_frame,
)
from tokens import END_TOKENS
from vision import materialize_missing_images
from write_monitor import WriteMonitor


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
    __slots__ = (
        "length",
        "priority",
        "task",
        "transient",
        "need",
        "visual",
        "greedy",
        "start",
        "queued",
        "slot",
        "pin_mask",
        "cached",
        "cancelled",
        "stopped",
        "anchor",
        "first",
        "trace",
        "slices",
        "generated",
        "decode_ms",
        "decode_tokens",
        "wait",
    )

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

    def write_frame(self, pipe, prompt, output, remaining, sampling, images):
        return write_agent_frame(
            pipe,
            transient=self.transient,
            base_length=self.length,
            anchor=self.anchor,
            slot=self.slot,
            pin_mask=self.pin_mask,
            remaining=remaining,
            sampling=sampling,
            prompt=prompt,
            output=output,
            images=images,
        )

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
        cached = int(done["cached_tokens"])
        ttft = done["prefill_ms"]
        decode = done["decode_ms"]
        accepted = done["avg_accept_len"]
        mem = done["footprint_gib"]
        # Each slice emits one prefill token before starting its decode timer.
        if emitted > 1 and decode is not None:
            self.decode_tokens += emitted - 1
            self.decode_ms += float(decode)
        first_slice = self.cached is None
        if first_slice:
            self.cached = cached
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
        return 0.0 if mem is None else float(mem)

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

    MAINTENANCE = "maintenance"

    def __init__(self):
        self.cv = threading.Condition()
        self.active = None
        self.waiting = []
        self.next = None
        self.yields = 0

    def is_job_active(self):
        return isinstance(self.active, Job)

    def release_maintenance(self):
        with self.cv:
            if self.active == self.MAINTENANCE:
                self.active = None
                self.cv.notify_all()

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


_SYSCTLBYNAME = ctypes.CDLL(None).sysctlbyname
_SYSCTLBYNAME.argtypes = [
    ctypes.c_char_p,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_SYSCTLBYNAME.restype = ctypes.c_int


def pressure():
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    if _SYSCTLBYNAME(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(level),
        ctypes.byref(size),
        None,
        0,
    ):
        return 1
    return level.value


class AgentRequestError(ValueError):
    """Per-request error returned cleanly by the native engine without corrupting the stream."""


class SlotMemory:
    """Monotonic ages for residency, independent of global model idle time.

    Updates and snapshots are serialized by the worker queue condition.
    """

    def __init__(self, timeout=None):
        self.timeout = (
            max(0, int(os.getenv("Q4_SLOT_IDLE_SECONDS", "1800")))
            if timeout is None
            else timeout
        )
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
        eligible = (
            i
            for i, last in self.used.items()
            if i < len(CAPACITY)
            and i != selected
            and now - last >= self.timeout
            and now >= self.retry.get(i, 0)
        )
        return min(eligible, key=self.used.get, default=None)

    def snapshot(self):
        now = CLOCK()
        slots = [
            dict(
                s,
                idle_seconds=int(now - self.used[s["slot"]])
                if s["slot"] in self.used
                else None,
            )
            for s in self.report.get("slots", [])
        ]
        return dict(
            self.report,
            slots=slots,
            kv_bytes=sum(s["kv_bytes"] for s in slots),
            snapshot_bytes=sum(s["snapshot_bytes"] for s in slots),
            reclaimed=self.reclaimed,
            deferred=self.deferred,
            released_bytes=self.released_bytes,
        )


class Worker:
    def __init__(self, encoder, config=None):
        self.encoder = encoder
        self.config = config or WorkerConfig.from_env(limit=LIMIT)
        self.config.prepare_cache_dir()
        self.client = NativeClient()
        self.encoding = threading.Lock()
        self.queue = Queue()
        self.admit = threading.BoundedSemaphore(16)
        self.background = threading.BoundedSemaphore(14)
        self.used = CLOCK()
        self.slot_memory = SlotMemory(self.config.slot_idle_seconds)
        self.last_trim = 0
        self.mem = 0
        self.store = {}
        self.recent = deque(maxlen=40)
        self.errors = self.stops = self.completed = 0
        self.cancels = self.trims = self.invalid_calls = 0
        self.monitor = WriteMonitor(self.config.state_dir)
        self.cold_int8 = self.config.cold_int8
        self.last_save = self.retry_save = 0
        self.save_after = self.config.save_seconds
        self.trim_gib = self.config.trim_gib
        self.trim_after = self.config.trim_seconds
        self.unload_after = self.config.unload_seconds

    def record_invalid_call(self):
        with self.queue.cv:
            self.invalid_calls += 1

    def _update_store(self, raw_payload):
        snapshot = parse_store_frame(raw_payload)
        with self.queue.cv:
            self.store = snapshot

    def info(self, details=True):
        writes = self.monitor.summary() if details else None
        disk = 0
        if details:
            for path in self.config.cache_dir.glob("v*-*/*"):
                try:
                    if path.suffix in (".idx", ".kv", ".state", ".tmp"):
                        disk += path.stat().st_size
                except OSError:
                    continue
        with self.queue.cv:
            running = self.queue.active
            return dict(
                loaded=self.client.is_running(),
                active=self.queue.is_job_active(),
                queued=len(self.queue.waiting),
                active_priority=running.priority if self.queue.is_job_active() else None,
                queued_by_priority={
                    k: sum(job.priority == k for job in self.queue.waiting)
                    for k in ("foreground", "normal", "background")
                },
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
                store=dict(self.store),
                writes=writes,
                policy=self.config.policy_dict(slot_idle_seconds=self.slot_memory.timeout),
                recent=list(self.recent),
            )

    def stop(self):
        self.client.stop()
        with self.queue.cv:
            self.mem = 0
            self.slot_memory.reset()
        with self.encoding:
            self.encoder.clear()

    def lines(self, pulse, check=None):
        return self.client.read_lines(CLOCK, pulse, check)

    def start(self, pulse):
        if self.client.is_running():
            return
        if self.client.proc:
            self.stop()
        env = self.config.subprocess_env(CAPACITY[1], self.monitor.root)
        with self.queue.cv:
            self.store = {}
        self.client.spawn(LIMIT, env)
        for line in self.lines(pulse):
            if line == "READY":
                return

    def interrupt(self, *, pause=False, stopped=False):
        sig = signal.SIGUSR2 if pause else signal.SIGUSR1
        self.client.interrupt(signal.SIGURG if stopped else sig)

    def _run_slice(self, job, prompt, output, n, pulse, sampling, images):
        """Yield one native frame's tokens and return whether it was paused."""
        cold = bool(job.trace) and not self.client.is_running()
        started_load = CLOCK() if cold else 0.0
        self.start(pulse)
        if cold:
            job.trace.add_load_ms((CLOCK() - started_load) * 1000.0)
        perf = memory = None
        prev_store = self.store
        slice_tokens = 0
        input_count = job.write_frame(
            self.client.proc.stdin, prompt, output, n - len(output), sampling, images,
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
            # Hot path: emitted tokens dominate output; check TOK first.
            if line.startswith("TOK "):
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
                done = parse_done_frame(line[5:])
                with self.queue.cv:
                    cur_store = dict(self.store)
                    if memory is not None:
                        self.slot_memory.update(memory, True)
                        if job.trace:
                            job.trace.row["slot_memory"] = memory
                mem = job.record_slice(
                    done, slice_tokens, perf, input_count, prev_store, cur_store
                )
                with self.queue.cv:
                    self.mem = mem
                return paused
            elif line.startswith("PERF "):
                perf = json.loads(line[5:])
            elif line.startswith("SLOT "):
                job.slot = int(line[5:])
            elif line.startswith("STORE "):
                self._update_store(line[6:])
            elif line.startswith("MEMORY "):
                memory = json.loads(line[7:])
            elif line.startswith("CANDIDATES ") and job.trace and job.slices == 1:
                job.trace.row.setdefault("ssd_candidates", int(line[11:]))
            elif line.startswith("ERR "):
                raise AgentRequestError(line[4:])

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
            while True:
                prev_slot = job.slot
                try:
                    paused = yield from self._run_slice(
                        job, prompt, output, n, pulse, sampling, images,
                    )
                except AgentRequestError as exc:
                    if (
                        str(exc) == "MISSING_IMAGE_DATA"
                        and not output
                        and any(isinstance(p, (bytes, bytearray)) for _, _, _, p in images)
                    ):
                        job.slot = prev_slot
                        # All payloads become arrays, so a second miss cannot retry.
                        images = materialize_missing_images(images)
                        continue
                    raise
                if (
                    not paused
                    or job.cancelled or job.stopped
                    or len(output) >= n
                    or (output and output[-1] in END_TOKENS)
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
                with self.queue.cv:
                    self.completed += 1
                    self.stops += int(job.stopped)
        except AgentRequestError:
            # Native engine rejected the request cleanly; keep the 35B process alive.
            raise
        except BaseException:
            # Only the current owner can invalidate the native byte stream.
            if self.queue.active is job:
                self.stop()
            with self.queue.cv:
                self.errors += 1
            raise
        finally:
            summary = job.summary()
            with self.queue.cv:
                self.used = CLOCK()
                if job.cancelled:
                    self.cancels += 1
                self.recent.append(summary)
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
        if not self.client.proc:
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
        if (
            elapsed >= self.save_after
            and self.last_save < self.used
            and now >= self.retry_save
            and self.store.get("enabled")
        ):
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
            self.queue.active = Queue.MAINTENANCE
        try:
            return self._perform_maintenance(cmd, slot)
        except Exception as exc:
            print(f"maintenance error ({cmd}): {type(exc).__name__}", file=sys.stderr)
            with self.queue.cv:
                self.errors += 1
            self.stop()
            return False
        finally:
            self.queue.release_maintenance()

    def _perform_maintenance(self, cmd, slot):
        if not self.client.proc:
            return cmd != "SAVE"
        if self.client.proc.poll() is not None:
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
        memory = None
        for instruction in commands:
            self.client.send_command(instruction)
            for line in self.lines(lambda: None):
                if line.startswith("ERR "):
                    return False
                if line.startswith("MEMORY "):
                    memory = json.loads(line[7:])
                elif line.startswith("STORE "):
                    self._update_store(line[6:])
                elif line.startswith("IDLE "):
                    footprint, success = parse_idle_frame(line[5:])
                    with self.queue.cv:
                        self.mem = footprint
                        if memory is not None:
                            self.slot_memory.update(memory, False)
                    ok = ok and success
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
        with self.queue.cv:
            if ok and first in ("SAVE", "IDLESAVE", "TRIM", "PACK"):
                self.last_save = CLOCK()
            if not ok:
                self.retry_save = CLOCK() + 60
            if trimming:
                self.last_trim = CLOCK()
                self.trims += 1
        if trimming:
            with self.encoding:
                self.encoder.clear()
        if cmd in ("UNLOAD", "EVICT"):
            self.stop()
        return ok

    def unload_idle(self):
        while True:
            time.sleep(10)
            self.maintenance()
