"""Single Metal owner, bounded request admission and cooperative token scheduling."""

from collections import deque
from concurrent.futures import Future
import queue
import subprocess
import sys
import threading
import time

from config import DEFAULT_SAMPLING, LIMIT, WorkerConfig
from maintenance import IdlePolicy, TRIMMING, pressure
from native_client import AgentRequestError, NativeClient
from tokens import END_TOKENS
from vision import materialize_missing_images
from write_monitor import WriteMonitor


CLOCK = time.monotonic


class Job:
    def __init__(self, ids, budget, sampling=DEFAULT_SAMPLING):
        self.length = len(ids)
        self.priority = "normal"
        self.task = "chat"
        self.transient = False
        self.sampling = sampling
        self.start = self.queued = CLOCK()
        self.ids, self.budget = ids, budget
        self.images = ()
        self.handle = self.decoder = self.error = None
        self.last_token = None
        self.outputs = queue.Queue(maxsize=129)  # one reserved entry for completion
        self.finished = threading.Event()
        self.emitted = 0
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

    def accept(self, tokens):
        if not tokens or self.cancelled:
            return
        if self.first is None:
            self.first = CLOCK()
            if self.trace:
                self.trace.first_token(self)
        deltas = []
        for token in tokens:
            self.generated += 1
            self.last_token = token
            delta = self.decoder.push(token)
            if delta:
                deltas.append(delta)
            if self.decoder.stopped:
                self.stopped = True
                break
        if deltas:
            if self.outputs.qsize() >= self.outputs.maxsize - 1:
                raise ConnectionError("Slow output consumer")
            self.outputs.put_nowait(deltas)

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

    def record(self, done, before):
        self.cached = done["cached_tokens"]
        self.decode_tokens = max(0, self.emitted - 1)
        self.decode_ms = done["decode_ms"] or 0.0
        if self.trace:
            def delta(key):
                return max(0, done["store"][key] - before.get(key, 0))

            restored, errors = done.get("restored_tokens", 0), delta("errors")
            self.trace.segment(
                done.get("perf"), done["prefill_ms"], self.decode_ms,
                self.emitted, done["footprint_gib"], ssd_written=delta("written_bytes"),
                ssd_restored=restored, ssd_errors=errors,
            )
            if self.trace.jobs[0] is self:
                self.trace.row["ssd_candidates"] = done.get("ssd_candidates")
                self.trace.row["cache_result"] = self.cache_result(restored, errors)
            if "memory" in done:
                self.trace.row["memory"] = done["memory"]

    def summary(self):
        return dict(
            prompt=self.length,
            priority=self.priority, task=self.task, transient=self.transient,
            cached=self.cached or 0,
            generated=self.generated,
            decode_tokens=self.decode_tokens,
            decode_ms=round(self.decode_ms, 3),
            decode_tps=round(self.decode_tokens * 1000 / self.decode_ms, 2) if self.decode_ms > 0 else None,
            slices=self.slices,
            queue_ms=round(self.wait * 1000),
            first_ms=round((self.first - self.start) * 1000) if self.first else None,
            total_ms=round((CLOCK() - self.start) * 1000),
            cancelled=self.cancelled,
            stopped=self.stopped,
        )


class Queue:
    """Only the scheduler chooses the next job, at native step boundaries."""

    MAINTENANCE = "maintenance"
    PRIORITY = {"foreground": 0, "normal": 1, "background": 2}

    def __init__(self):
        self.cv = threading.Condition()
        self.active = None
        self.waiting = []
        self.yields = 0
        self.since = 0
        self.granted = False
        self.thread = self.maintenance = None

    def choose(self, capacity, now):
        current = self.active
        if not self.waiting or (current and (current.cancelled or self.granted)):
            return current
        live = [j for j in self.waiting if j.handle is not None]
        if current and current.handle is not None:
            live.append(current)
        background = sum(j.priority == "background" for j in live)

        def eligible(j):
            if j.handle is not None:
                return True
            if capacity and len(live) >= capacity:
                return False
            return j.priority != "background" or background < max(1, capacity - 1)

        def rank(j):
            priority = -1 if now - j.queued >= 5 else self.PRIORITY[j.priority]
            return priority, j.queued

        other = min(filter(eligible, self.waiting), key=rank, default=None)
        if not current or not other:
            return current or other
        priority = rank(other)[0]
        if priority < 0:
            return other
        if priority < self.PRIORITY[current.priority] and (
            other.handle is None or current.priority == "background"
        ):
            return other
        # A short interactive request may run alongside a long streaming turn.
        if now - self.since >= 0.5 and (other.priority != "background" or current.priority == "background"):
            return other
        return current

    def take(self, capacity):
        now = CLOCK()
        job = self.choose(capacity, now)
        if job is not self.active:
            self.waiting.remove(job)
            if self.active:
                self.active.queued = now
                self.waiting.append(self.active)
                self.yields += 1
            self.active = job
            self.granted = True
            self.since = now
            job.wait += now - job.queued
            job.slices += 1
        return job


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
        self.memory = {}
        self.idle = IdlePolicy(self.config)
        self.mem = 0
        self.store = {}
        self.recent = deque(maxlen=40)
        self.errors = self.stops = self.completed = 0
        self.cancels = self.invalid_calls = 0
        self.monitor = WriteMonitor(self.config.state_dir)

    def _wake(self):
        q = self.queue
        if q.thread is None:
            q.thread = threading.Thread(target=self._schedule, name="metal-scheduler", daemon=True)
            q.thread.start()
        q.cv.notify()

    def record_invalid_call(self):
        with self.queue.cv:
            self.invalid_calls += 1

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
                    for k in Queue.PRIORITY
                },
                max_concurrent=self.client.capacity or None,
                max_seq_len=LIMIT,
                yields=self.queue.yields,
                completed=self.completed,
                stopped=self.stops,
                disk_gib=round(disk / 2**30, 2) if details else None,
                cancelled=self.cancels,
                errors=self.errors,
                invalid_calls=self.invalid_calls,
                trims=self.idle.trims,
                footprint_gib=self.mem,
                memory=dict(self.memory),
                store=dict(self.store),
                writes=writes,
                policy=self.config.policy_dict(),
                recent=list(self.recent),
            )

    def stop(self):
        self.client.stop()
        with self.queue.cv:
            self.mem = 0
            self.memory = {}
            self.queue.cv.notify_all()
        with self.encoding:
            self.encoder.clear()

    def generate(self, job, decoder, images, pulse, emit):
        """Only the HTTP thread writes to the client. Slow sockets never hold Metal."""
        job.decoder, job.images = decoder, images
        with self.queue.cv:
            self.queue.waiting.append(job)
            self._wake()
        try:
            while True:
                try:
                    deltas = job.outputs.get(timeout=4)
                except queue.Empty:
                    pulse()
                    continue
                if deltas is None:
                    break
                for delta in deltas:
                    emit(delta)
        finally:
            if not job.finished.is_set():
                job.cancelled = True
                job.finished.wait()
        if job.error:
            raise job.error
        emit(decoder.flush())
        return "stop" if job.last_token in END_TOKENS or job.stopped else "length"

    def _schedule(self):
        q = self.queue
        while True:
            with q.cv:
                q.cv.wait_for(lambda: q.active or q.waiting)
                maintenance = q.maintenance
                if not maintenance:
                    # Closing a parked job does not switch away from the active one.
                    job = next((j for j in q.waiting if j.cancelled), None) or q.take(self.client.capacity)
            if maintenance:
                cmd, result = maintenance
                ok = self._run_maintenance(cmd)
                with q.cv:
                    q.active = q.maintenance = None
                result.set_result(ok)
                continue
            try:
                self._advance(job)
            except Exception as exc:
                # Handles cannot cross a process restart. Leave unopened requests queued.
                print(f"Metal worker failed: {exc}", file=sys.stderr)
                self.stop()
                with q.cv:
                    for j in [q.active, *q.waiting]:
                        if j and (j is job or j.handle is not None):
                            self._complete(j, RuntimeError("Metal process lost"))

    def _advance(self, job):
        if job.cancelled:
            return self._finish(job)
        if not self.client.is_running():
            if self.client.proc:
                if job.handle or any(j.handle for j in self.queue.waiting):
                    raise RuntimeError("Metal worker exited")
                self.stop()
            start = CLOCK()
            self.store = {}
            env = self.config.subprocess_env(self.monitor.root)
            self.client.spawn(LIMIT, env, persist=self.config.persist)
            if job.trace:
                job.trace.add_load_ms((CLOCK() - start) * 1000)
            return
        try:
            if job.handle is None:
                job.handle = self.client.open(job.ids, job.budget, job.sampling, job.images,
                                              transient=job.transient, anchor=job.anchor)
                return
            ended, tokens = self.client.step(job.handle)
        except AgentRequestError as exc:
            if (str(exc) == "MISSING_IMAGE_DATA" and not job.emitted
                    and any(isinstance(p, (bytes, bytearray)) for _, _, _, p in job.images)):
                self.client.close(job.handle, False)
                job.handle = None
                try:
                    job.images = materialize_missing_images(job.images)
                except Exception as error:
                    self._finish(job, error)
                return
            return self._finish(job, exc)

        self.queue.granted = False
        job.emitted += len(tokens)
        try:
            job.accept(tokens)
        except Exception as exc:
            return self._finish(job, exc)
        if ended or job.stopped or job.cancelled:
            self._finish(job)

    def _finish(self, job, error=None):
        if job.handle is not None:
            done = self.client.close(job.handle, not job.cancelled and error is None)
            job.record(done, self.store)
            self._metrics(done)
        with self.queue.cv:
            self._complete(job, error)

    def _metrics(self, result):
        with self.queue.cv:
            self.store = result["store"]
            self.mem = result["footprint_gib"] or 0.0
            self.memory = result.get("memory", {})

    def _complete(self, job, error):
        self.used = CLOCK()
        self.recent.append(job.summary())
        if job.cancelled:
            self.cancels += 1
        elif error:
            self.errors += 1
        else:
            self.completed += 1
            self.stops += int(job.stopped)
        if self.queue.active is job:
            self.queue.active = None
        elif job in self.queue.waiting:
            self.queue.waiting.remove(job)
        job.ids = job.decoder = job.images = job.handle = None
        job.error = error
        job.finished.set()
        job.outputs.put_nowait(None)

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
            result = Future()
            self.queue.active = Queue.MAINTENANCE
            self.queue.maintenance = cmd, result
            self._wake()
        return result.result()

    def _run_maintenance(self, cmd):
        try:
            return self._perform_maintenance(cmd)
        except AgentRequestError:
            return False
        except Exception as exc:
            print(f"maintenance error ({cmd}): {type(exc).__name__}", file=sys.stderr)
            with self.queue.cv:
                self.errors += 1
            self.stop()
            return False

    def _perform_maintenance(self, cmd):
        if not self.client.proc:
            return cmd != "SAVE"
        if self.client.proc.poll() is not None:
            self.stop()
            return cmd != "SAVE"
        if cmd == "SAVE" and not self.store.get("enabled"):
            return False

        if cmd == "RECLAIM":
            timeout = self.config.slot_idle_seconds
            if timeout <= 0:
                return False
            before = self.memory.get("released_bytes", 0)
            ok = self._maintenance_step(f"RECLAIM {timeout}")
            if ok:
                released = max(0, self.memory.get("released_bytes", 0) - before)
                print(f"reclaim=True released_bytes={released}", flush=True)
            return ok

        first = {"UNLOAD": "IDLESAVE", "EVICT": "FLUSH"}.get(cmd, cmd)
        trimming = cmd in TRIMMING
        ok = self._maintenance_step(first)
        with self.queue.cv:
            self.idle.record(first, ok, CLOCK())
        if trimming:
            with self.encoding:
                self.encoder.clear()
        if cmd in ("UNLOAD", "EVICT"):
            self.stop()
        return ok

    def _maintenance_step(self, instruction):
        result = self.client.maintain(instruction)
        self._metrics(result)
        return result["ok"]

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
