"""Content-free performance and resource records for the local inference service."""
from collections import Counter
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
import unicodedata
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


def _finite(value, default=0.0):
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
            if not fields or len(fields) not in (10, 11, 12, 17):
                raise ValueError("missing or incompatible PERF1")
            new, steps, proposed, accepted, lookups, hits = map(int, fields[:6])
            if (min(new, steps, proposed, accepted, lookups, hits) < 0
                    or accepted > proposed or hits > lookups):
                raise ValueError("invalid counters")
            if not all(math.isfinite(float(v)) for v in (*fields[6:12], prefill, decode)):
                self.row["perf_complete"] = False
            pg, dg, vg, rg = (_finite(v) for v in fields[6:10])
            vis = _finite(fields[10]) if len(fields) > 10 else 0.0
            ssd = _finite(fields[11]) if len(fields) > 11 else 0.0
            if len(fields) == 17:
                img_total, img_skipped, vis_calls, vis_lru, vis_gpu = map(int, fields[12:17])
                if (min(img_total, img_skipped, vis_calls, vis_lru, vis_gpu) < 0
                        or img_skipped > img_total or vis_lru + vis_gpu != vis_calls):
                    raise ValueError("invalid vision counters")
                has_vis_counters = True
            else:
                img_total = img_skipped = vis_calls = vis_lru = vis_gpu = 0
        except (TypeError, ValueError, OverflowError):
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


def _parse_line(line, cutoff):
    try:
        r = json.loads(line)
        if not isinstance(r, dict) or r.get("version") != 1:
            return None
        if datetime.fromisoformat(r["timestamp"]).timestamp() < cutoff:
            return None
        return r
    except (ValueError, TypeError, KeyError, OverflowError, OSError, RecursionError):
        return None


def recent(hours):
    cutoff = time.time() - hours * 3600
    for path in sorted(directory().glob("inference-????-??-??.jsonl")):
        try:
            if path.stat().st_mtime < cutoff:
                continue
            with path.open("rb") as f:
                for line in f:
                    r = _parse_line(line, cutoff)
                    if r is not None:
                        yield r
        except FileNotFoundError:
            continue


def _reverse_lines(f):
    # Seek from the end so --last 10 need not read an entire busy day.
    end = f.seek(0, os.SEEK_END)
    tail = b""
    while end:
        start = max(0, end - 65536)
        f.seek(start)
        lines = (f.read(end - start) + tail).split(b"\n")
        tail = lines[0]
        yield from reversed(lines[1:])
        end = start
    if tail:
        yield tail


def recent_tail(hours, count):
    cutoff = time.time() - hours * 3600
    items = []
    for path in sorted(directory().glob("inference-????-??-??.jsonl"), reverse=True):
        try:
            if path.stat().st_mtime < cutoff:
                continue
            with path.open("rb") as f:
                for line in _reverse_lines(f):
                    r = _parse_line(line, cutoff)
                    if r is not None:
                        items.append(r)
                        if len(items) >= count:
                            items.reverse()
                            return items
        except FileNotFoundError:
            continue
    items.reverse()
    return items


def _infer_ttft(r):
    if r.get("infer_ttft_ms") is not None:
        return r["infer_ttft_ms"]
    if r.get("model_ttft_ms") is not None:
        return max(0.0, float(r["model_ttft_ms"]) - float(r.get("load_ms") or 0.0))
    return None


def _peak_mem(r):
    if r.get("peak_memory_gib") is not None:
        return r["peak_memory_gib"]
    return r.get("memory_gib")


def _quantile(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[math.ceil(len(s) * q) - 1]


def summary(rows):
    def speed(a, b, scale=1000):
        valid = [r for r in rows if r.get(b) and (a != "prefill_tokens" or r.get(a))]
        return ratio(sum(r.get(a, 0) for r in valid), sum(r[b] for r in valid), scale)

    def cache_pct():
        num = den = 0
        for r in rows:
            if "initial_cached_tokens" in r and r.get("context_tokens"):
                num += r.get("initial_cached_tokens") or 0
                den += r["context_tokens"]
            elif r.get("prompt_tokens"):
                num += r.get("cached_tokens") or 0
                den += r["prompt_tokens"]
        return ratio(num, den, 100)

    # Keep the existing cold-load-adjusted metrics for compatibility.
    ttfts = [v for v in (_infer_ttft(r) for r in rows) if v is not None]
    actual = [r["model_ttft_ms"] for r in rows if r.get("model_ttft_ms") is not None]
    engine = [r["engine_ttft_ms"] for r in rows if r.get("engine_ttft_ms") is not None]
    active = [r for r in rows if r.get("prefill_tokens") and r.get("prefill_ms")]
    visibles = [
        r["visible_ttft_ms"]
        for r in rows
        if r.get("stream") and r.get("visible_ttft_ms") is not None
    ]
    queues = [r["queue_ms"] for r in rows if r.get("queue_ms") is not None]
    totals = [r["total_ms"] for r in rows if r.get("total_ms") is not None]
    return dict(
        count=len(rows),
        ttft_p50=_quantile(actual, 0.5),
        ttft_p95=_quantile(actual, 0.95),
        engine_p95=_quantile(engine, 0.95),
        model_p50=_quantile(ttfts, 0.5),
        model_p95=_quantile(ttfts, 0.95),
        visible_p95=_quantile(visibles, 0.95),
        queue_p95=_quantile(queues, 0.95),
        total_p95=_quantile(totals, 0.95),
        cache_pct=cache_pct(),
        prefill=ratio(sum(r["prefill_tokens"] for r in active),
                      sum(r.get("prefill_active_ms", r["prefill_ms"]) for r in active), 1000),
        decode=speed("decode_tokens", "decode_ms"),
        draft_pct=speed("draft_accepted", "draft_proposed", 100),
        per_step=speed("decode_tokens", "steps", 1),
    )


def resource_summary(rows):
    mems = [v for v in (_peak_mem(r) for r in rows) if v is not None]
    cold = [float(r["load_ms"]) for r in rows if (r.get("load_ms") or 0) > 0]
    n = len(rows)

    def avg(key):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    lookup_prop = sum(int(r.get("lookup_proposed") or 0) for r in rows)
    lookup_acc = sum(int(r.get("lookup_accepted") or 0) for r in rows)
    vision_rows = [float(r["vision_ms"]) for r in rows if (r.get("vision_ms") or 0) > 0]
    ssd_restored_tokens = sum(int(r.get("ssd_restored_tokens") or 0) for r in rows)
    ssd_restore_ms = round(sum(float(r.get("ssd_restore_ms") or 0.0) for r in rows), 1)
    ssd_timed_tokens = sum(
        int(r.get("ssd_restored_tokens") or 0)
        for r in rows
        if (r.get("ssd_restore_ms") or 0) > 0
    )
    ssd_restore_tps = (
        ratio(ssd_timed_tokens, ssd_restore_ms, 1000)
        if ssd_timed_tokens and ssd_restore_ms > 0
        else None
    )
    return dict(
        count=n,
        cold_starts=len(cold),
        max_load_ms=round(max(cold), 1) if cold else 0.0,
        peak_memory_gib=round(max(mems), 2) if mems else None,
        median_memory_gib=round(_quantile(mems, 0.5), 2) if mems else None,
        avg_prefill_gpu_ms=avg("prefill_gpu_ms"),
        avg_draft_gpu_ms=avg("draft_gpu_ms"),
        avg_verify_gpu_ms=avg("verify_gpu_ms"),
        avg_rollback_gpu_ms=avg("rollback_gpu_ms"),
        vision_requests=len(vision_rows),
        avg_vision_ms=round(sum(vision_rows) / len(vision_rows), 1) if vision_rows else None,
        lookup_proposed=lookup_prop,
        lookup_accepted=lookup_acc,
        lookup_pct=ratio(lookup_acc, lookup_prop, 100),
        ssd_written_bytes=sum(int(r.get("ssd_written_bytes") or 0) for r in rows),
        ssd_restored_tokens=ssd_restored_tokens,
        ssd_restore_ms=ssd_restore_ms,
        ssd_restore_tps=ssd_restore_tps,
        ssd_errors=sum(int(r.get("ssd_errors") or 0) for r in rows),
    )


def _display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text, width, align="right"):
    gap = max(0, width - _display_width(text))
    return text + (" " * gap) if align == "left" else (" " * gap) + text


def _fmt_bytes(n):
    for factor, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        if n >= factor:
            return f"{n / factor:.2f} {unit}"
    return f"{n} B"


def report(hours):
    all_rows = list(recent(hours))
    success = [r for r in all_rows if r.get("status") == 200]
    rows = [r for r in success if r.get("perf_complete", True)]
    res = resource_summary(rows)
    cold_note = f"    冷启动 {res['cold_starts']} 次（峰值加载 {res['max_load_ms']:.1f} ms）" if res["cold_starts"] else ""
    print(f"最近 {hours} 小时    共 {len(all_rows)} 次    成功 {len(success)} 次    缺少性能计数 {len(success)-len(rows)} 次{cold_note}    {directory()}")
    print("结束原因", dict(Counter(r.get("finish_reason", "unknown") for r in all_rows)))
    outcomes = Counter(r["cache_result"] for r in rows if r.get("cache_result"))
    if outcomes:
        print("首轮缓存", dict(outcomes))
    builds = Counter(r.get("build") for r in rows if r.get("build"))
    if builds:
        print("服务版本及样本数", dict(builds))
    print("耗时 ms，TTFT 含排队和冷启动，引擎列扣除准备、排队和加载，可见列仅统计流式。速度 token/s。仅汇总计数完整的成功请求。")
    cols = (
        ("分组", 10, "left"),
        ("次数", 6, "right"),
        ("TTFT P50", 10, "right"),
        ("TTFT P95", 10, "right"),
        ("引擎P95", 9, "right"),
        ("可见P95", 9, "right"),
        ("排队P95", 9, "right"),
        ("总时P95", 9, "right"),
        ("缓存%", 7, "right"),
        ("prefill", 9, "right"),
        ("decode", 8, "right"),
        ("草稿%", 7, "right"),
        ("每步产出", 9, "right"),
    )
    print(" ".join(_pad(name, w, al) for name, w, al in cols))
    groups = {
        "全部": rows,
        "工具调用": [r for r in rows if r.get("finish_reason") == "tool_calls"],
    }
    for name, key in (("前台", "foreground"), ("普通", "normal"), ("后台", "background")):
        matched = [r for r in rows if r.get("priority") == key]
        if matched:
            groups[name] = matched
    for lo, hi in zip((0, 16, 128, 256), (16, 128, 256, 513)):
        groups[f"{lo}–{min(hi, 512)}K"] = [
            r for r in rows if lo * 1024 <= (r.get("context_tokens") or 0) < hi * 1024
        ]
    keys = (
        "ttft_p50",
        "ttft_p95",
        "engine_p95",
        "visible_p95",
        "queue_p95",
        "total_p95",
        "cache_pct",
        "prefill",
        "decode",
        "draft_pct",
        "per_step",
    )
    for name, group in groups.items():
        if not group:
            continue
        result = summary(group)
        cells = [_pad(name, cols[0][1], "left"), _pad(str(len(group)), cols[1][1])]
        for idx, k in enumerate(keys, start=2):
            v = result[k]
            cells.append(_pad("-" if v is None else f"{v:.1f}", cols[idx][1]))
        print(" ".join(cells))
    if rows:
        mem_txt = (
            f"段末采样峰值 {res['peak_memory_gib']:.2f} GiB / 中位 {res['median_memory_gib']:.2f} GiB"
            if res["peak_memory_gib"] is not None
            else "-"
        )
        gpu_parts = []
        for label, key in (
            ("prefill", "avg_prefill_gpu_ms"),
            ("draft", "avg_draft_gpu_ms"),
            ("verify", "avg_verify_gpu_ms"),
            ("rollback", "avg_rollback_gpu_ms"),
        ):
            if res[key] is not None:
                gpu_parts.append(f"{label}={res[key]:.1f}")
        if res["avg_vision_ms"] is not None:
            gpu_parts.append(f"vision={res['avg_vision_ms']:.1f}({res['vision_requests']}次)")
        gpu_txt = " / ".join(gpu_parts) if gpu_parts else "-"
        lookup_txt = (
            f"{res['lookup_pct']:.1f}% ({res['lookup_accepted']}/{res['lookup_proposed']})"
            if res["lookup_pct"] is not None
            else "-"
        )
        ssd_restore_txt = f"{res['ssd_restored_tokens']:,} tok"
        if res["ssd_restore_ms"] > 0:
            tps_part = f", {res['ssd_restore_tps']:,.0f} tok/s" if res["ssd_restore_tps"] is not None else ""
            ssd_restore_txt += f" ({res['ssd_restore_ms']:.1f} ms{tps_part})"
        print(f"资源与GPU    内存 {mem_txt}    每请求阶段均值(ms) {gpu_txt}")
        print(
            f"缓存与查表   Lookup {lookup_txt}    SSD恢复 {ssd_restore_txt}"
            f"    观测到缓存写入增量 {_fmt_bytes(res['ssd_written_bytes'])}    缓存错误 {res['ssd_errors']}"
        )


def last_requests(count):
    cols = (
        ("时间", 19, "left"),
        ("上下文", 7, "right"),
        ("复用", 7, "right"),
        ("新算", 7, "right"),
        ("尝试", 4, "right"),
        ("输出", 6, "right"),
        ("TTFTms", 9, "right"),
        ("引擎ms", 8, "right"),
        ("可见ms", 8, "right"),
        ("prefill", 8, "right"),
        ("decode", 7, "right"),
        ("草稿%", 6, "right"),
        ("每步", 6, "right"),
        ("内存G", 6, "right"),
        ("结束原因", 10, "left"),
    )
    print(" ".join(_pad(name, w, al) for name, w, al in cols))
    for r in recent_tail(720, count):
        def fmt(val, scale=1, digits=1):
            return "—" if val is None else f"{val * scale:.{digits}f}"

        cached = r.get("initial_cached_tokens", r.get("cached_tokens", 0))
        vis = r.get("visible_ttft_ms") if r.get("stream") else None
        vals = (
            str(r.get("timestamp", ""))[:19].replace("T", " "),
            str(r.get("context_tokens", 0)),
            str(cached or 0),
            str(r.get("prefill_tokens", 0)),
            str(r.get("attempts", 1)),
            str(r.get("completion_tokens", 0)),
            fmt(r.get("model_ttft_ms")),
            fmt(r.get("engine_ttft_ms")),
            fmt(vis),
            fmt(r.get("prefill_tps")),
            fmt(r.get("decode_tps")),
            fmt(r.get("draft_acceptance"), 100),
            fmt(r.get("tokens_per_step")),
            fmt(_peak_mem(r), digits=2),
            str(r.get("finish_reason", "unknown")) if r.get("status") == 200
            else f"{r.get('status', '-')} {r.get('finish_reason', 'unknown')}",
        )
        print(" ".join(_pad(v, cols[i][1], cols[i][2]) for i, v in enumerate(vals)))
