"""Single Metal owner, bounded request admission and cooperative token scheduling."""

from array import array
from write_monitor import WriteMonitor
from collections import deque
from pathlib import Path
import ctypes
import hashlib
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


def prefix_blocks(ids):
    # Scheduling hints only. Reuse is always decided by full native comparison.
    # Keep no conversation content after the job and no hashes in logs.
    if len(ids) < 1024:
        return ()
    data = memoryview(array("i", ids)).cast("B")
    return tuple(hashlib.blake2s(data[i:i+4096], digest_size=12).digest()
                 for i in range(0, len(data)-4095, 4096))


class Job:
    def __init__(self, ids, budget, visual, temperature):
        self.length = len(ids)
        self.priority = "normal"
        self.task = "chat"
        self.transient = False
        self.blocks = () if visual else prefix_blocks(ids)
        self.new_tokens = self.length
        self.preferred = None
        self.need = len(ids) + budget
        self.visual = visual
        self.greedy = temperature == 0
        self.start = self.queued = CLOCK()
        self.slot = None
        self.cached = None
        self.cancelled = self.stopped = False
        self.anchor = 0
        self.first = None
        self.trace = None
        self.slices = 0
        self.generated = 0
        self.wait = 0


class Queue:
    """A suspended continuation reserves its slot. Never interleave vision state."""

    def __init__(self):
        self.cv = threading.Condition()
        self.active = None
        self.waiting = []
        self.next = None
        self.yields = 0
        self.prefixes = {}

    def estimate(self, job):
        # Called once at admission, never in the per-token preemption loop.
        best = 0
        for slot, blocks in self.prefixes.items():
            if job.need > CAPACITY[slot]:
                continue
            match = 0
            for a, b in zip(blocks, job.blocks):
                if a != b:
                    break
                match += 1024
            if match > best:
                best = match
                job.preferred = slot
        job.new_tokens = job.length - best
        if job.trace is not None and job.trace.jobs[0] is job:
            job.trace.row["estimated_new_tokens"] = job.new_tokens

    def remember(self, job):
        if not job.visual and job.slot is not None:
            with self.cv:
                self.prefixes[job.slot] = () if job.cancelled else job.blocks

    def eligible(self, candidate, held):
        if candidate.slot is not None:
            return True
        if not held:
            return True
        return not candidate.visual and any(
            i not in held and candidate.need <= c for i, c in enumerate(CAPACITY)
        )

    def choose(self, extra=None):
        held = {j.slot for j in self.waiting if j.slot is not None}
        if extra is not None:
            held.add(extra)

        def rank(job):
            # Age out both boosts. Time already spent waiting still counts
            # while newer short requests arrive. Resume uses its own clock.
            cost = 0 if job.generated else min(4, job.new_tokens / 2048)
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
            else:
                self.estimate(job)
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
                if held and job.slot is None:
                    job.slot = next(
                        i
                        for i in (job.preferred, 2, 1, 0)
                        if i is not None and i not in held and job.need <= CAPACITY[i]
                    )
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
            elif not other.slices and other.new_tokens <= 1024:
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
        if not self.timeout or selected not in range(3):
            return None
        eligible = (i for i, last in self.used.items()
                    if i < 3 and i != selected and now - last >= self.timeout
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
        self.minimum = min(524288, max(256, int(os.getenv("Q4_CACHE_MIN","16384"))))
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
            self.queue.prefixes.clear()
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

    def generate(
        self, job, ids, n, pulse, temp=0.0, top_p=1.0, top_k=0, seed=None, images=()
    ):
        try:
            self.queue.acquire(job, pulse)
        except (ConnectionError, OSError):
            job.cancelled = True
            with self.queue.cv:
                self.cancels += 1
            raise
        output = array("i")
        decode_ms = 0.0
        decode_tokens = 0
        try:
            # Pack a long prompt once. On resume the native reader still sees
            # one contiguous token stream, with the emitted suffix after it.
            prompt = array("i", ids)
            while True:
                cold = bool(job.trace) and (not self.proc or self.proc.poll() is not None)
                started_load = CLOCK() if cold else 0.0
                self.start(pulse)
                if cold:
                    job.trace.add_load_ms((CLOCK() - started_load) * 1000.0)
                perf = None
                prev_store = getattr(self, "store", None) or {}
                prev_written = prev_store.get("written_bytes", 0)
                prev_restored = prev_store.get("restored_tokens", 0)
                prev_store_errors = prev_store.get("errors", 0)
                is_resume = bool(output)
                input_count = len(prompt) + len(output)
                slice_tokens = 0
                reserve = "" if job.slot is None else f"R {job.slot} "
                if job.anchor:
                    reserve = f"ANCHOR {job.anchor} " + reserve
                # BASE separates the original template from replayed output.
                # ANCHOR is a different boundary used only for checkpoints.
                if output:
                    reserve = f"BASE {job.length} " + reserve
                if job.transient:
                    reserve = "TRANSIENT " + reserve
                seed_arg = -1 if seed is None else seed
                hdr = f"{reserve}S {n - len(output)} 1 {temp:.6g} {top_p:.6g} {top_k} {seed_arg} @{input_count}\n"
                pipe = self.proc.stdin
                pipe.write(hdr.encode())
                pipe.write(prompt)
                if output:
                    pipe.write(output)
                pipe.write(struct.pack("<II", 0x56345131, len(images)))
                for key, gh, gw, patches in images:
                    pipe.write(struct.pack("<QIII", key, 1, gh, gw))
                    pipe.write(memoryview(patches).cast("B"))
                pipe.flush()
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
                    except (OSError, ConnectionError):
                        job.cancelled = True
                        self.interrupt()

                for line in self.lines(heartbeat, check):
                    if line.startswith("ERR "):
                        raise AgentRequestError(line[4:])
                    if line.startswith("SLOT "):
                        job.slot = int(line.split()[1])
                    if line.startswith("CANDIDATES ") and job.trace and job.slices == 1:
                        job.trace.row.setdefault("ssd_candidates", int(line.split()[1]))
                    if line.startswith("PERF1 "):
                        perf = line.split()[1:]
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
                    if line.startswith("DONE "):
                        _, cached, ttft, decode, al, mem = line.split()
                        # Each slice emits one prefill token before starting
                        # its decode timer. Sum decode times across slices.
                        if slice_tokens > 1:
                            decode_tokens += slice_tokens - 1
                            decode_ms += float(decode)
                        if job.trace:
                            cur_store = getattr(self, "store", None) or {}
                            job.trace.segment(
                                perf,
                                ttft,
                                decode,
                                slice_tokens,
                                mem,
                                is_resume=is_resume,
                                ssd_written=max(0, cur_store.get("written_bytes", 0) - prev_written),
                                ssd_restored=max(0, cur_store.get("restored_tokens", 0) - prev_restored),
                                ssd_errors=max(0, cur_store.get("errors", 0) - prev_store_errors),
                            )
                        if job.cached is None:
                            job.cached = int(cached)
                            if job.trace and job.trace.jobs[0] is job:
                                row = job.trace.row
                                if job.visual:
                                    reason = "vision"
                                elif job.cached:
                                    restored = cur_store.get("restored_tokens", 0) > prev_restored
                                    reason = "ssd" if restored else "ram"
                                elif job.transient:
                                    reason = "transient"
                                elif cur_store.get("errors", 0) > prev_store_errors:
                                    reason = "store_error"
                                elif row.get("ssd_candidates"):
                                    reason = "prefix_mismatch"
                                elif "ssd_candidates" in row:
                                    reason = "no_candidate"
                                else:
                                    reason = "ram_miss"
                                row["cache_result"] = reason
                        self.mem = float(mem)
                        print(
                            f"prompt={input_count} cached={cached} ttft_ms={ttft} decode_ms={decode} accepted={al} GB={mem} slot={job.slot}",
                            flush=True,
                        )
                        break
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
                except (ConnectionError, OSError):
                    job.cancelled = True
                    break
            self.queue.remember(job)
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
            self.recent.append(
                dict(
                    prompt=job.length,
                    priority=job.priority, task=job.task, transient=job.transient,
                    estimated_new_tokens=job.new_tokens,
                    cached=job.cached or 0,
                    generated=job.generated,
                    decode_tokens=decode_tokens,
                    decode_ms=round(decode_ms, 3),
                    decode_tps=round(decode_tokens * 1000 / decode_ms, 2) if decode_ms > 0 else None,
                    slot=job.slot,
                    slices=job.slices,
                    queue_ms=round(job.wait * 1000),
                    first_ms=round((job.first - job.start) * 1000)
                    if job.first
                    else None,
                    total_ms=round((CLOCK() - job.start) * 1000),
                    cancelled=job.cancelled,
                    stopped=job.stopped,
                )
            )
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

    def maintenance(self, cmd):
        slot = int(cmd.split()[1]) if cmd.startswith("RECLAIM ") else None
        guard = getattr(self, "_idle_guard", None)
        check = getattr(guard, "spec", None) if guard else None
        with self.queue.cv:
            if self.queue.active or self.queue.waiting:
                return False
            if check is not None:
                used_seen, min_idle = check
                if self.used != used_seen or CLOCK() - self.used < min_idle:
                    return False
            if slot is not None:
                if self.slot_memory.candidate(CLOCK()) != slot:
                    return False
                prior = self.slot_memory.report["slots"][slot]
                released = prior["kv_bytes"] + prior["snapshot_bytes"]
            self.queue.active = "maintenance"
        try:
            if self.proc:
                if self.proc.poll() is not None:
                    self.stop()
                    return cmd != "SAVE"
                # Metal/ObjC releases some buffers at the end of a command's
                # autorelease pool. Read footprint again after that boundary.
                if cmd == "SAVE" and not self.store.get("enabled"):
                    return False
                first = {"UNLOAD": "IDLESAVE", "EVICT": "FLUSH"}.get(cmd, cmd)
                trimming = cmd in ("PACK", "TRIM", "DROP")
                commands = [first, "FLUSH"] if trimming or slot is not None else [first]
                ok = True
                for instruction in commands:
                    self.proc.stdin.write((instruction+"\n").encode())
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
                            self.queue.prefixes.pop(slot, None)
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
                    with self.queue.cv:
                        self.queue.prefixes.clear()
                    with self.encoding:
                        self.encoder.clear()
                    self.trims += 1
                if cmd in ("UNLOAD", "EVICT"):
                    self.stop()
                return ok
            return cmd != "SAVE"
        except Exception:
            self.errors += 1
            self.stop()
            return False
        finally:
            self.queue.release("maintenance")

    def unload_idle(self):
        guard = getattr(self, "_idle_guard", None)
        if guard is None:
            guard = self._idle_guard = threading.local()
        while True:
            time.sleep(10)
            with self.queue.cv:
                if not self.proc or self.queue.active or self.queue.waiting:
                    continue
                used = self.used
                last_trim = self.last_trim
                last_save = self.last_save
                mem = self.mem
                retry_save = self.retry_save
                store_enabled = self.store.get("enabled")
                slot = self.slot_memory.candidate(CLOCK())
            now = CLOCK()
            elapsed = now - used
            level = pressure()
            cmd = None
            min_idle = 0
            if level >= 4 and elapsed > 15:
                cmd, min_idle = "EVICT", 15
            elif level >= 2 and elapsed > 10 and last_trim < used:
                cmd, min_idle = "DROP", 10
            elif elapsed >= self.unload_after:
                cmd, min_idle = "UNLOAD", self.unload_after
            elif (last_trim < used and elapsed >= self.trim_after
                  and mem > self.trim_gib):
                cmd, min_idle = ("PACK" if self.cold_int8 else "TRIM"), self.trim_after
            elif (elapsed >= self.save_after and last_save < used
                  and now >= retry_save and store_enabled):
                cmd, min_idle = "IDLESAVE", self.save_after
            elif slot is not None and elapsed >= 5:
                cmd, min_idle = f"RECLAIM {slot}", 5
            if cmd is not None:
                guard.spec = (used, min_idle)
                try:
                    self.maintenance(cmd)
                finally:
                    guard.spec = None
