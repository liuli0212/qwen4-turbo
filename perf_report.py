"""Offline log querying, quantile aggregation and Chinese console reports."""
from collections import Counter
from datetime import datetime
import json
import math
import os
import time
import unicodedata

from config import format_bytes
from inference_log import directory, ratio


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
    return format_bytes(n, include_tb=False)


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
