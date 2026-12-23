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

_INT_STAT_KEYS = (
    "prefill_tokens",
    "resume_tokens",
    "decode_tokens",
    "engine_tokens",
    "steps",
    "draft_proposed",
    "draft_accepted",
    "lookup_proposed",
    "lookup_accepted",
    "ssd_written_bytes",
    "ssd_restored_tokens",
    "ssd_errors",
    "images_total",
    "images_skipped_by_kv",
    "vision_encoder_calls",
    "vision_lru_hits",
    "vision_gpu_encodes",
)

_FLOAT_STAT_KEYS = (
    "load_ms",
    "vision_ms",
    "ssd_restore_ms",
    "prefill_ms",
    "prefill_active_ms",
    "resume_ms",
    "decode_ms",
    "prefill_gpu_ms",
    "resume_gpu_ms",
    "draft_gpu_ms",
    "verify_gpu_ms",
    "rollback_gpu_ms",
)


def directory():
    if os.getenv("Q4_PERF_DIR"):
        return Path(os.environ["Q4_PERF_DIR"])
    if os.getenv("Q4_CACHE_DIR"):
        return Path(os.environ["Q4_CACHE_DIR"]) / ".monitor" / "performance"
    return Path.home() / ".local/state/qwen4-turbo/performance"


_PERF_INT_KEYS = (
    "prefill_tokens",
    "steps",
    "draft_proposed",
    "draft_accepted",
    "lookup_proposed",
    "lookup_accepted",
)

_PERF_FLOAT_KEYS = (
    "prefill_gpu_ms",
    "draft_gpu_ms",
    "verify_gpu_ms",
    "rollback_gpu_ms",
    "vision_ms",
    "ssd_restore_ms",
)

_PERF_VISION_KEYS = (
    "images_total",
    "images_skipped_by_kv",
    "vision_encoder_calls",
    "vision_lru_hits",
    "vision_gpu_encodes",
)


def _coerce_perf_dict(fields):
    if isinstance(fields, dict):
        return fields, all(k in fields for k in _PERF_VISION_KEYS)
    if not fields or len(fields) not in (10, 11, 12, 17):
        raise ValueError("missing or incompatible PERF frame")
    data = dict(zip(_PERF_INT_KEYS, fields[:6]))
    for idx, key in enumerate(_PERF_FLOAT_KEYS, start=6):
        if idx < len(fields):
            data[key] = fields[idx]
    if len(fields) == 17:
        data.update(zip(_PERF_VISION_KEYS, fields[12:17]))
    return data, len(fields) == 17


def _is_finite(value):
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite(value, default=0.0):
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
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
        # A missing, truncated or incompatible optional telemetry frame must
        # never abort a generation. DONE still supplies the decode duration.
        has_vis_counters = False
        try:
            data, has_vis_counters = _coerce_perf_dict(fields)
            new, steps, proposed, accepted, lookups, hits = (
                int(data[k]) for k in _PERF_INT_KEYS
            )
            if (min(new, steps, proposed, accepted, lookups, hits) < 0
                    or accepted > proposed or hits > lookups):
                raise ValueError("invalid counters")
            present_floats = [
                data[k] for k in _PERF_FLOAT_KEYS[:4]
            ] + [
                data[k] for k in _PERF_FLOAT_KEYS[4:] if k in data
            ]
            if not all(_is_finite(v) for v in (*present_floats, prefill, decode)):
                self.row["perf_complete"] = False
            pg, dg, vg, rg, vis, ssd = (_finite(data.get(k)) for k in _PERF_FLOAT_KEYS)
            if has_vis_counters:
                img_total, img_skipped, vis_calls, vis_lru, vis_gpu = (
                    int(data[k]) for k in _PERF_VISION_KEYS
                )
                if (min(img_total, img_skipped, vis_calls, vis_lru, vis_gpu) < 0
                        or img_skipped > img_total or vis_lru + vis_gpu != vis_calls):
                    raise ValueError("invalid vision counters")
            else:
                img_total = img_skipped = vis_calls = vis_lru = vis_gpu = 0
        except (KeyError, TypeError, ValueError, OverflowError):
            self.row["perf_complete"] = False
            new = steps = proposed = accepted = lookups = hits = 0
            pg = dg = vg = rg = vis = ssd = 0.0
            img_total = img_skipped = vis_calls = vis_lru = vis_gpu = 0
        prefill_val = max(0.0, _finite(prefill))
        decode_val = max(0.0, _finite(decode))
        ssd_val = max(0.0, ssd)
        vis_val = max(0.0, vis)
        if is_resume:
            self._ints["resume_tokens"] += max(0, new)
            self._floats["resume_ms"] += prefill_val
            self._floats["resume_gpu_ms"] += max(0.0, pg)
        else:
            self._ints["prefill_tokens"] += max(0, new)
            self._floats["prefill_ms"] += prefill_val
            if new:
                overhead = ssd_val + (vis_val if has_vis_counters else 0.0)
                compute_ms = max(0.0, prefill_val - overhead)
                self._floats["prefill_active_ms"] += compute_ms if compute_ms > 0.0 else prefill_val
            self._floats["prefill_gpu_ms"] += max(0.0, pg)
            self._ints["images_total"] += max(0, img_total)
            self._ints["images_skipped_by_kv"] += max(0, img_skipped)
        self._ints["vision_encoder_calls"] += max(0, vis_calls)
        self._ints["vision_lru_hits"] += max(0, vis_lru)
        self._ints["vision_gpu_encodes"] += max(0, vis_gpu)
        self._ints["engine_tokens"] += emitted
        self._ints["decode_tokens"] += max(0, int(emitted) - 1)
        self._ints["steps"] += max(0, steps)
        self._ints["draft_proposed"] += max(0, proposed)
        self._ints["draft_accepted"] += max(0, accepted)
        self._ints["lookup_proposed"] += max(0, lookups)
        self._ints["lookup_accepted"] += max(0, hits)
        self._ints["ssd_written_bytes"] += max(0, int(ssd_written))
        self._ints["ssd_restored_tokens"] += max(0, int(ssd_restored))
        self._ints["ssd_errors"] += max(0, int(ssd_errors))
        self._floats["vision_ms"] += vis_val
        self._floats["ssd_restore_ms"] += ssd_val
        self._floats["decode_ms"] += decode_val
        self._floats["draft_gpu_ms"] += max(0.0, dg)
        self._floats["verify_gpu_ms"] += max(0.0, vg)
        self._floats["rollback_gpu_ms"] += max(0.0, rg)
        mem = _finite(memory, default=-1.0)
        if mem >= 0.0:
            mem = round(mem, 3)
            self.row["memory_gib"] = mem
            prev_peak = self.row["peak_memory_gib"]
            self.row["peak_memory_gib"] = mem if prev_peak is None else max(prev_peak, mem)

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
