"""Single Metal owner, bounded request admission and cooperative token scheduling."""

from array import array
from collections import deque
import json
import signal
import subprocess
import sys
import threading
import time

from config import DEFAULT_SAMPLING, LIMIT, WorkerConfig
from maintenance import IdlePolicy, SlotMemory, TRIMMING, pressure
from native_client import (
    NativeClient,
    parse_done_frame,
    parse_idle_frame,
    parse_perf_frame,
    parse_store_frame,
    write_agent_frame,
)
from tokens import END_TOKENS
from vision import materialize_missing_images
from write_monitor import WriteMonitor


SLOT_COUNT = 3
CLOCK = time.monotonic


class Job:
    __slots__ = (
        "length",
        "priority",
        "task",
        "transient",
        "need",
        "sampling",
        "can_pause",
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

    def __init__(self, ids, budget, visual, sampling=DEFAULT_SAMPLING):
        self.length = len(ids)
        self.priority = "normal"
        self.task = "chat"
        self.transient = False
        self.need = len(ids) + budget
        self.sampling = sampling
        # Resuming replays emitted tokens but starts a new RNG stream.
        # Only unseeded sampling can do this without breaking reproducibility.
        self.can_pause = not visual and (sampling.temperature == 0 or sampling.seed is None)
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

    def write_frame(self, pipe, prompt, output, remaining, images):
        s = self.sampling
        return write_agent_frame(
            pipe,
            transient=self.transient,
            base_length=self.length,
            anchor=self.anchor,
            slot=self.slot,
            pin_mask=self.pin_mask,
            remaining=remaining,
            sampling=f"{s.temperature:.9g} {s.top_p:.9g} {s.top_k} {-1 if s.seed is None else s.seed}",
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
    PRIORITY_DELAY = {"foreground": 0, "normal": 2, "background": 7}

    def __init__(self):
        self.cv = threading.Condition()
        self.active = None
        self.waiting = []
        self.next = None
        self.yields = 0

    def held_slots(self):
        return {job.slot for job in self.waiting if job.slot is not None}

    def rank(self, job):
        # The fixed delays let older jobs outlive both priority and size boosts.
        cost = 0 if job.generated else min(4, job.length / 2048)
        return job.queued + cost + self.PRIORITY_DELAY[job.priority]

    def choose(self, extra=None):
        held = self.held_slots()
        if extra is not None:
            held.add(extra)
        # Resumes own their slot. A new job needs any free slot.
        limit = LIMIT if len(held) < SLOT_COUNT else 0
        ready = [j for j in self.waiting if j.slot is not None or j.need <= limit]
        return min(ready, key=self.rank, default=None)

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
                while self.active is not None or (self.next or self.choose()) is not job:
                    if self.cv.wait(2):
                        continue
                    self.cv.release()
                    try:
                        pulse()
                    finally:
                        self.cv.acquire()
                self.next = None
                self.waiting.remove(job)
                job.pin_mask = 0 if job.slot is not None else sum(1 << s for s in self.held_slots())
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

    def release(self, owner):
        with self.cv:
            if self.active is owner:
                self.active = None
                self.cv.notify_all()


class AgentRequestError(ValueError):
    """Per-request error returned cleanly by the native engine without corrupting the stream."""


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
        self.slot_memory = SlotMemory(self.config.slot_idle_seconds, SLOT_COUNT)
        self.idle = IdlePolicy(self.config)
        self.mem = 0
        self.store = {}
        self.recent = deque(maxlen=40)
        self.errors = self.stops = self.completed = 0
        self.cancels = self.invalid_calls = 0
        self.monitor = WriteMonitor(self.config.state_dir)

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
            running = self.queue.active if isinstance(self.queue.active, Job) else None
            return dict(
                loaded=self.client.is_running(),
                active=running is not None,
                queued=len(self.queue.waiting),
                active_priority=running.priority if running else None,
                queued_by_priority={
                    k: sum(job.priority == k for job in self.queue.waiting)
                    for k in Queue.PRIORITY_DELAY
                },
                slot_limits=[LIMIT] * SLOT_COUNT,
                yields=self.queue.yields,
                completed=self.completed,
                stopped=self.stops,
                disk_gib=round(disk / 2**30, 2) if details else None,
                cancelled=self.cancels,
                errors=self.errors,
                invalid_calls=self.invalid_calls,
                trims=self.idle.trims,
                footprint_gib=self.mem,
                memory=self.slot_memory.snapshot(CLOCK()),
                store=dict(self.store),
                writes=writes,
                policy=self.config.policy_dict(),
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
        env = self.config.subprocess_env(self.monitor.root)
        with self.queue.cv:
            self.store = {}
        self.client.spawn(LIMIT, env)
        for line in self.lines(pulse):
            if line == "READY":
                return

    def interrupt(self, *, pause=False, stopped=False):
        sig = signal.SIGUSR2 if pause else signal.SIGUSR1
        self.client.interrupt(signal.SIGURG if stopped else sig)

    def _run_slice(self, job, prompt, output, n, pulse, images):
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
            self.client.proc.stdin, prompt, output, n - len(output), images,
        )
        paused = False
        started = CLOCK()

        def check():
            nonlocal paused
            if job.cancelled or job.stopped or paused or not job.can_pause:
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
                        self.slot_memory.update(memory, used_at=CLOCK())
                        if job.trace:
                            job.trace.row["slot_memory"] = memory
                mem = job.record_slice(
                    done, slice_tokens, perf, input_count, prev_store, cur_store
                )
                with self.queue.cv:
                    self.mem = mem
                return paused
            elif line.startswith("PERF "):
                perf = parse_perf_frame(line[5:])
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

    def generate(self, job, ids, n, pulse, images=()):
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
            while True:
                prev_slot = job.slot
                try:
                    paused = yield from self._run_slice(
                        job, prompt, output, n, pulse, images,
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

    def maintenance(self, cmd=None):
        # Decide and reserve under the same lock. An incoming job can neither
        # invalidate the idle decision nor take the stream before we claim it.
        with self.queue.cv:
            if self.queue.active or self.queue.waiting:
                return False
            now = CLOCK()
            if cmd is None:
                if not self.client.proc:
                    return False
                cmd = self.idle.choose(now, self.used, pressure(), self.mem, self.store.get("enabled"))
                if cmd is None:
                    return False
            slot = None
            if cmd == "RECLAIM" or cmd.startswith("RECLAIM "):
                slot = self.slot_memory.candidate(now)
                if slot is None:
                    return False
                # Explicit requests may name a slot that became active meanwhile.
                if cmd != "RECLAIM" and cmd != f"RECLAIM {slot}":
                    return False
                cmd = f"RECLAIM {slot}"
            self.queue.active = Queue.MAINTENANCE
        try:
            return self._perform_maintenance(cmd, slot)
        except AgentRequestError:
            return False
        except Exception as exc:
            print(f"maintenance error ({cmd}): {type(exc).__name__}", file=sys.stderr)
            with self.queue.cv:
                self.errors += 1
            self.stop()
            return False
        finally:
            self.queue.release(Queue.MAINTENANCE)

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
        trimming = cmd in TRIMMING
        ok = self._maintenance_step(first)
        if trimming or slot is not None:
            # Measure after Metal drains the first command's autorelease pool,
            # even if the native worker declined a slot reclamation.
            flushed = self._maintenance_step("FLUSH")
            ok = ok and flushed
        if slot is not None:
            with self.queue.cv:
                self.slot_memory.record_reclaim(slot, released, ok, CLOCK())
            print(f"slot={slot} reclaim={ok} released_bytes={released if ok else 0}", flush=True)
            return ok
        with self.queue.cv:
            self.idle.record(first, ok, CLOCK())
        if trimming:
            with self.encoding:
                self.encoder.clear()
        if cmd in ("UNLOAD", "EVICT"):
            self.stop()
        return ok

    def _maintenance_step(self, instruction):
        self.client.send_command(instruction)
        memory = None
        for line in self.lines(lambda: None):
            if line.startswith("ERR "):
                raise AgentRequestError(line[4:])
            if line.startswith("MEMORY "):
                memory = json.loads(line[7:])
            elif line.startswith("STORE "):
                self._update_store(line[6:])
            elif line.startswith("IDLE "):
                footprint, ok = parse_idle_frame(line[5:])
                with self.queue.cv:
                    self.mem = footprint
                    if memory is not None:
                        self.slot_memory.update(memory)
                return ok
        raise RuntimeError("Missing IDLE response")

    def unload_idle(self):
        # This timer must also run when the Metal process has been unloaded.
        # A short-lived scanner takes namespace locks, never the request queue.
        period = self.config.cache_gc_seconds if self.config.persist else 0
        next_scan = CLOCK() + period
        while True:
            time.sleep(10)
            self.maintenance()
            if period and CLOCK() >= next_scan:
                try:
                    subprocess.run(
                        [self.client.binary, "--cache-gc"],
                        env=self.config.subprocess_env(self.monitor.root),
                        check=True, timeout=120,
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"SSD GC maintenance failed ({type(exc).__name__})", file=sys.stderr)
                next_scan = CLOCK() + period
