"""Content-free performance and resource records for the local inference service."""
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
import threading
import time
import uuid

CLOCK = time.monotonic
_lock = threading.Lock()
_cleaned = None
_warned = False
_build = Path(__file__).resolve().parent.name
BUILD = _build if re.fullmatch(r"[0-9]{8}-[0-9]{6}", _build) else None

_PERF_INT_KEYS = (
    "prefill_tokens",
    "steps",
    "draft_proposed",
    "draft_accepted",
    "lookup_proposed",
    "lookup_accepted",
)

_GPU_TIMINGS = (
    "prefill_gpu_ms",
    "draft_gpu_ms",
    "verify_gpu_ms",
    "rollback_gpu_ms",
)
_OPTIONAL_TIMINGS = ("vision_ms", "ssd_restore_ms")
_PERF_FLOAT_KEYS = _GPU_TIMINGS + _OPTIONAL_TIMINGS

_PERF_VISION_KEYS = (
    "images_total",
    "images_skipped_by_kv",
    "vision_encoder_calls",
    "vision_lru_hits",
    "vision_gpu_encodes",
)

# Legacy positional frames ended after GPU timings, vision time, SSD
# restore time or the full group of image counters, in that order.
_LEGACY_KEYS = _PERF_INT_KEYS + _PERF_FLOAT_KEYS + _PERF_VISION_KEYS
_INT_STAT_KEYS = _PERF_INT_KEYS + _PERF_VISION_KEYS + (
    "resume_tokens", "decode_tokens", "engine_tokens",
    "ssd_written_bytes", "ssd_restored_tokens", "ssd_errors",
)
_FLOAT_STAT_KEYS = _PERF_FLOAT_KEYS + (
    "load_ms", "prefill_ms", "prefill_active_ms", "resume_ms", "decode_ms", "resume_gpu_ms",
)


def directory():
    if os.getenv("Q4_PERF_DIR"):
        return Path(os.environ["Q4_PERF_DIR"])
    if os.getenv("Q4_CACHE_DIR"):
        return Path(os.environ["Q4_CACHE_DIR"]) / ".monitor" / "performance"
    return Path.home() / ".local/state/qwen4-turbo/performance"


def _counter(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("invalid PERF counter")
    n = int(value)
    if not 0 <= n < 2**63:
        raise ValueError("PERF counter out of range")
    return n


def _parse_perf(fields):
    """Validate counters as a group before adding any of them to a request."""
    if isinstance(fields, (list, tuple)) and len(fields) in (10, 11, 12, 17):
        fields = dict(zip(_LEGACY_KEYS, fields))
    if not isinstance(fields, dict):
        raise ValueError("missing or incompatible PERF frame")

    counts = {key: _counter(fields[key]) for key in _PERF_INT_KEYS}
    if (counts["draft_accepted"] > counts["draft_proposed"]
            or counts["lookup_accepted"] > counts["lookup_proposed"]):
        raise ValueError("invalid acceptance counters")
    if any(key in fields for key in _PERF_VISION_KEYS):
        counts.update((key, _counter(fields[key])) for key in _PERF_VISION_KEYS)
        if (counts["images_skipped_by_kv"] > counts["images_total"]
                or counts["vision_lru_hits"] + counts["vision_gpu_encodes"] != counts["vision_encoder_calls"]):
            raise ValueError("invalid vision counters")

    timings = {key: fields[key] for key in _GPU_TIMINGS}
    for key in _OPTIONAL_TIMINGS:
        timings[key] = fields.get(key, 0.0)
    return counts, timings


def _finite(value, default=0.0):
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return num if math.isfinite(num) else default


def _host_peak_rss_gib():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2
    return round(raw / scale, 3)


def append(row):
    global _cleaned
    now = datetime.now().astimezone()
    day = now.date()
    root = directory()
    data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with _lock:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = root / f"inference-{day}.jsonl"
        fd = os.open(path, os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "ab") as f:
            f.write(data)
        if _cleaned != (root, day):
            for p in root.glob("inference-????-??-??.jsonl"):
                try:
                    old = datetime.strptime(p.name, "inference-%Y-%m-%d.jsonl").date()
                except ValueError:
                    continue
                if old <= day - timedelta(days=30):
                    p.unlink(missing_ok=True)
            _cleaned = (root, day)


def ratio(n, d, scale=1):
    return round(n * scale / d, 4) if d else None


class Trace:
    __slots__ = ("start", "jobs", "_ints", "_floats", "row")

    def __init__(self, model):
        self.start = CLOCK()
        self.jobs = []
        self._ints = {k: 0 for k in _INT_STAT_KEYS}
        self._floats = {k: 0.0 for k in _FLOAT_STAT_KEYS}
        self.row = dict(
            version=1,
            build=BUILD,
            timestamp=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            id="chatcmpl-" + uuid.uuid4().hex,
            model=model,
            status=500,
            finish_reason="error",
            context_tokens=0,
            initial_cached_tokens=0,
            tools=0,
            images=0,
            effort=None,
            stream=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            prepare_ms=0.0,
            engine_ttft_ms=None,
            first_queue_ms=None,
            first_load_ms=None,
            perf_complete=True,
            reasoning_ttft_ms=None,
            visible_ttft_ms=None,
            tool_calls=0,
            memory_gib=None,
            peak_memory_gib=None,
            host_peak_rss_gib=None,
        )

    def elapsed(self):
        return round(1000.0 * (CLOCK() - self.start), 3)

    def add_load_ms(self, ms):
        self._floats["load_ms"] += max(0.0, _finite(ms))

    def first_token(self, job):
        # Snapshot these before subsequent yields and tool retries add more
        # queue/load time. Include IPC, vision and prefix restoration.
        if self.row["engine_ttft_ms"] is None:
            load = self._floats["load_ms"]
            self.row["first_load_ms"] = round(load, 3)
            self.row["first_queue_ms"] = round(job.wait * 1000, 3)
            active = (job.first - job.start - job.wait) * 1000 - load
            self.row["engine_ttft_ms"] = round(max(0, active), 3)

    def reasoning(self):
        if self.row["reasoning_ttft_ms"] is None:
            self.row["reasoning_ttft_ms"] = self.elapsed()

    def visible(self):
        if self.row["visible_ttft_ms"] is None:
            self.row["visible_ttft_ms"] = self.elapsed()

    def _duration(self, value):
        ms = _finite(value, default=None)
        if ms is None:
            self.row["perf_complete"] = False
            return 0.0
        return max(0.0, ms)

    def segment(
        self,
        fields,
        prefill,
        decode,
        emitted,
        memory,
        *,
        is_resume=False,
        ssd_written=0,
        ssd_restored=0,
        ssd_errors=0,
    ):
        # DONE and STORE are independent of the optional PERF frame.
        prefill_ms = self._duration(prefill)
        self._floats["resume_ms" if is_resume else "prefill_ms"] += prefill_ms
        self._floats["decode_ms"] += self._duration(decode)
        self._ints["engine_tokens"] += emitted
        self._ints["decode_tokens"] += max(0, emitted - 1)
        self._ints["ssd_written_bytes"] += max(0, int(ssd_written))
        self._ints["ssd_restored_tokens"] += max(0, int(ssd_restored))
        self._ints["ssd_errors"] += max(0, int(ssd_errors))
        mem = _finite(memory, default=-1.0)
        if mem >= 0.0:
            mem = round(mem, 3)
            self.row["memory_gib"] = mem
            prev_peak = self.row["peak_memory_gib"]
            self.row["peak_memory_gib"] = mem if prev_peak is None else max(prev_peak, mem)

        try:
            counts, raw_times = _parse_perf(fields)
        except (KeyError, ValueError):
            self.row["perf_complete"] = False
            return

        times = {key: self._duration(value) for key, value in raw_times.items()}
        if is_resume:
            # Replayed images were counted on the first slice. Actual encoder
            # calls and their costs still count on every slice.
            counts.pop("images_total", None)
            counts.pop("images_skipped_by_kv", None)
            counts["resume_tokens"] = counts.pop("prefill_tokens")
            times["resume_gpu_ms"] = times.pop("prefill_gpu_ms")
        elif counts["prefill_tokens"]:
            overhead = times["ssd_restore_ms"]
            if "images_total" in counts:
                overhead += times["vision_ms"]
            active_ms = prefill_ms - overhead
            self._floats["prefill_active_ms"] += active_ms if active_ms > 0 else prefill_ms

        for key, value in counts.items():
            self._ints[key] += value
        for key, value in times.items():
            self._floats[key] += value

    def finish(self):
        global _warned
        try:
            r, ints, floats = self.row, self._ints, self._floats
            first = next((j.first for j in self.jobs if j.first is not None), None)
            model_ttft = round((first - self.start) * 1000.0, 3) if first is not None else None
            load_ms = r["first_load_ms"]
            if load_ms is None:
                load_ms = round(floats["load_ms"], 3)
            infer_ttft = round(max(0.0, model_ttft - load_ms), 3) if model_ttft is not None else None
            initial_cached = (self.jobs[0].cached or 0) if self.jobs else 0
            r.update(
                total_ms=self.elapsed(),
                attempts=len(self.jobs),
                slices=sum(j.slices for j in self.jobs),
                queue_ms=round(sum(j.wait for j in self.jobs) * 1000.0, 3),
                model_ttft_ms=model_ttft,
                infer_ttft_ms=infer_ttft,
                initial_cached_tokens=initial_cached,
                prompt_tokens=sum(j.length for j in self.jobs),
                cached_tokens=sum(j.cached or 0 for j in self.jobs),
                completion_tokens=sum(j.generated for j in self.jobs),
                slots=[j.slot for j in self.jobs],
                stopped=any(j.stopped for j in self.jobs),
                host_peak_rss_gib=_host_peak_rss_gib(),
            )
            if r["status"] == 200 and any(j.cancelled for j in self.jobs):
                r.update(status=499, finish_reason="cancelled")
            r["discarded_tokens"] = max(0, ints["engine_tokens"] - r["completion_tokens"])
            r.update(ints)
            r.update({k: round(v, 3) for k, v in floats.items()})
            r.update(
                prefill_tps=ratio(ints["prefill_tokens"], floats["prefill_active_ms"], 1000)
                if ints["prefill_tokens"]
                else None,
                decode_tps=ratio(ints["decode_tokens"], floats["decode_ms"], 1000),
                draft_acceptance=ratio(ints["draft_accepted"], ints["draft_proposed"]),
                lookup_acceptance=ratio(ints["lookup_accepted"], ints["lookup_proposed"]),
                tokens_per_step=ratio(ints["decode_tokens"], ints["steps"]),
            )
            if not r["perf_complete"]:
                for k in ("prefill_tps", "draft_acceptance", "lookup_acceptance", "tokens_per_step"):
                    r[k] = None
            append(r)
        except Exception as exc:
            if not _warned:
                print("Performance log unavailable:", type(exc).__name__, file=sys.stderr)
                _warned = True
