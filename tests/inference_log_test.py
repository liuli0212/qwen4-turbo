"""Unit and integration tests for content-free performance and resource logging."""
from datetime import datetime, timedelta
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Condition
import tempfile
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WorkerConfig
import inference_log as il
from native_client import NativeClient, parse_done_frame, parse_idle_frame, parse_store_frame
import perf_report as pr
from maintenance import SlotMemory
from runtime import Job, Worker


def stub_worker():
    worker = Worker.__new__(Worker)
    worker.client = NativeClient()
    worker.client.proc = Mock(stdin=BytesIO())
    worker.client.proc.poll.return_value = None
    worker.start = Mock()
    worker.stop = Mock()
    worker.interrupt = Mock()
    worker.slot_memory = SlotMemory(timeout=1800, slot_count=3)
    worker.store = {}
    worker.queue = Mock(cv=Condition())
    worker.completed = worker.stops = worker.cancels = worker.errors = 0
    worker.recent = []
    return worker


def read_rows(root):
    rows = []
    for p in sorted(Path(root).glob("inference-*.jsonl")):
        for line in p.read_text().splitlines():
            rows.append(json.loads(line))
    return rows


def test_fixed_schema_and_nan_safety():
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"Q4_PERF_DIR": tmp}, clear=False):
            il._cleaned = None
            t_err = il.Trace("Qwen4-test")
            t_err.row.update(status=400, finish_reason="error")
            t_err.finish()

            t_nan = il.Trace("Qwen4-test")
            t_nan.row.update(status=200, finish_reason="stop", context_tokens=10, stream=True)
            t_nan.segment(
                ["10", "1", "5", "2", "0", "0", "nan", "inf", "12.5", "-inf"],
                "nan",
                "20.0",
                3,
                "31.5",
            )
            t_nan.finish()

            rows = read_rows(tmp)
            assert len(rows) == 2
            err_row, nan_row = rows
            for key in (
                "prefill_tokens",
                "resume_tokens",
                "decode_tokens",
                "steps",
                "load_ms",
                "vision_ms",
                "prefill_ms",
                "decode_ms",
                "memory_gib",
                "peak_memory_gib",
                "ssd_written_bytes",
                "ssd_restored_tokens",
                "context_tokens",
            ):
                assert key in err_row, f"missing key {key}"
            assert err_row["status"] == 400 and err_row["memory_gib"] is None
            assert nan_row["prefill_gpu_ms"] == 0.0 and nan_row["draft_gpu_ms"] == 0.0
            assert nan_row["verify_gpu_ms"] == 12.5 and nan_row["prefill_ms"] == 0.0


def test_multislice_resume_store_deltas_and_vision():
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"Q4_PERF_DIR": tmp}, clear=False):
            il._cleaned = None
            ids = [10, 20, 30, 40]
            job = Job(ids, 6, False, 0.0)
            trace = il.Trace("Qwen4-test")
            trace.row.update(context_tokens=len(ids), images=1, stream=True)
            job.trace = trace
            trace.jobs.append(job)

            worker = stub_worker()
            worker.client.proc.poll.side_effect = [1, None]  # Cold on slice 1, warm on slice 2
            worker.queue.yield_to_waiter.side_effect = [True, False]
            worker.store = dict(enabled=True, written_bytes=1000, restored_tokens=200, errors=0)

            slice_idx = 0

            def lines(heartbeat, check):
                nonlocal slice_idx
                slice_idx += 1
                if slice_idx == 1:
                    yield 'STORE {"enabled":true,"written_bytes":5000,"restored_tokens":202,"errors":0}'
                    yield "SLOT 0"
                    yield "TOK 1"
                    yield "TOK 2"
                    yield "TOK 3"
                    check()
                    yield (
                        'PERF {"prefill_tokens":2,"steps":1,"draft_proposed":5,"draft_accepted":2,'
                        '"lookup_proposed":0,"lookup_accepted":0,"prefill_gpu_ms":18.0,'
                        '"draft_gpu_ms":2.0,"verify_gpu_ms":10.0,"rollback_gpu_ms":0.5,"vision_ms":42.5}'
                    )
                    yield 'DONE {"cached_tokens":2,"prefill_ms":25.0,"decode_ms":30.0,"avg_accept_len":2.0,"footprint_gib":33.40}'
                else:
                    yield 'STORE {"enabled":true,"written_bytes":5500,"restored_tokens":202,"errors":1}'
                    yield "SLOT 0"
                    yield "TOK 4"
                    yield "TOK 5"
                    yield "TOK 6"
                    yield (
                        'PERF {"prefill_tokens":1,"steps":1,"draft_proposed":5,"draft_accepted":2,'
                        '"lookup_proposed":0,"lookup_accepted":0,"prefill_gpu_ms":4.0,'
                        '"draft_gpu_ms":2.0,"verify_gpu_ms":11.0,"rollback_gpu_ms":0.4,'
                        '"vision_ms":0.0}'
                    )
                    yield 'DONE {"cached_tokens":6,"prefill_ms":12.0,"decode_ms":20.0,"avg_accept_len":2.0,"footprint_gib":32.80}'

            worker.lines = lines
            ticks = iter([10.0, 11.5, 11.55, 11.6, 11.7, 11.75, 11.8, 11.9, 12.0, 12.1])
            with patch("runtime.CLOCK", side_effect=lambda: next(ticks)):
                trace.start = 9.9
                out = list(worker.generate(job, ids, 6, lambda: None))
            assert out == [1, 2, 3, 4, 5, 6]
            trace.row.update(status=200, finish_reason="length")
            trace.finish()

            row = read_rows(tmp)[0]
            # Slice 1 prefill is separated from slice 2 resume re-feed
            assert row["prefill_tokens"] == 2
            assert row["prefill_ms"] == 25.0
            assert row["resume_tokens"] == 1
            assert row["resume_ms"] == 12.0
            assert row["decode_tokens"] == 4
            assert row["decode_ms"] == 50.0
            assert row["vision_ms"] == 42.5
            # Peak memory preserves slice 1's 33.40 even though slice 2 dropped to 32.80
            assert row["memory_gib"] == 32.8
            assert row["peak_memory_gib"] == 33.4
            # Store deltas are per-request, not cumulative
            assert row["ssd_written_bytes"] == 4500
            assert row["ssd_restored_tokens"] == 2
            assert row["ssd_errors"] == 1
            # Cold load time separated from inference TTFT
            assert row["load_ms"] == 1500.0
            assert row["model_ttft_ms"] > 1500.0
            assert abs(row["infer_ttft_ms"] - (row["model_ttft_ms"] - row["load_ms"])) < 0.01


def test_streaming_visible_ttft_and_retry_cache_rate():
    rows = [
        # Streaming request: real visible TTFT = 80ms
        dict(
            version=1,
            timestamp=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            status=200,
            finish_reason="stop",
            stream=True,
            context_tokens=1000,
            initial_cached_tokens=0,
            prompt_tokens=1000,
            cached_tokens=0,
            model_ttft_ms=2080.0,
            load_ms=2000.0,
            infer_ttft_ms=80.0,
            visible_ttft_ms=85.0,
            queue_ms=1.0,
            total_ms=300.0,
            prefill_tokens=1000,
            prefill_ms=70.0,
            decode_tokens=20,
            decode_ms=200.0,
            steps=5,
            draft_proposed=30,
            draft_accepted=15,
            lookup_proposed=10,
            lookup_accepted=8,
            memory_gib=31.0,
            peak_memory_gib=32.5,
            prefill_gpu_ms=65.0,
            draft_gpu_ms=10.0,
            verify_gpu_ms=150.0,
            rollback_gpu_ms=2.0,
            ssd_written_bytes=2048,
            ssd_restored_tokens=0,
            ssd_errors=0,
        ),
        # Non-streaming retry request (even with legacy visible_ttft_ms == total_ms):
        # Must NOT pollute visible_p95 and must NOT fake ~49% cache hit.
        dict(
            version=1,
            timestamp=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            status=200,
            finish_reason="tool_calls",
            stream=False,
            context_tokens=3000,
            initial_cached_tokens=0,
            prompt_tokens=6040,
            cached_tokens=2980,
            model_ttft_ms=150.0,
            load_ms=0.0,
            infer_ttft_ms=150.0,
            visible_ttft_ms=4500.0,
            queue_ms=2.0,
            total_ms=4500.0,
            prefill_tokens=3060,
            prefill_ms=300.0,
            decode_tokens=40,
            decode_ms=400.0,
            steps=10,
            draft_proposed=50,
            draft_accepted=20,
            lookup_proposed=20,
            lookup_accepted=16,
            memory_gib=31.2,
            peak_memory_gib=31.2,
            prefill_gpu_ms=280.0,
            draft_gpu_ms=20.0,
            verify_gpu_ms=320.0,
            rollback_gpu_ms=4.0,
            ssd_written_bytes=0,
            ssd_restored_tokens=512,
            ssd_errors=0,
        ),
    ]
    s = pr.summary(rows)
    assert s["visible_p95"] == 85.0
    assert s["model_p50"] == 80.0
    assert s["model_p95"] == 150.0
    assert s["cache_pct"] == 0.0
    res = pr.resource_summary(rows)
    assert res["cold_starts"] == 1 and res["max_load_ms"] == 2000.0
    assert res["peak_memory_gib"] == 32.5
    assert res["lookup_pct"] == 80.0
    assert res["ssd_restored_tokens"] == 512 and res["ssd_written_bytes"] == 2048


def test_reverse_tail_retention_and_offline_status_cli():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as fake_home:
        root = Path(tmp)
        now = datetime.now().astimezone()
        old_day = (now - timedelta(days=35)).date()
        prev_day = (now - timedelta(days=1)).date()
        today = now.date()

        (root / f"inference-{old_day}.jsonl").write_text("{}\n")
        # Yesterday file + corrupt line
        y_row = dict(
            version=1,
            timestamp=(now - timedelta(hours=2)).isoformat(timespec="milliseconds"),
            status=200,
            finish_reason="stop",
            stream=True,
            context_tokens=512,
            prompt_tokens=512,
            cached_tokens=256,
            completion_tokens=16,
            model_ttft_ms=120.0,
            visible_ttft_ms=125.0,
            queue_ms=1.0,
            total_ms=250.0,
            prefill_tokens=256,
            prefill_ms=100.0,
            decode_tokens=15,
            decode_ms=120.0,
            steps=3,
            draft_proposed=15,
            draft_accepted=12,
            memory_gib=30.5,
            prefill_gpu_ms=90.0,
            draft_gpu_ms=5.0,
            verify_gpu_ms=100.0,
            rollback_gpu_ms=1.0,
        )
        (root / f"inference-{prev_day}.jsonl").write_text(
            "not-json\n" + json.dumps(y_row) + "\n"
        )
        # Today file via append() triggers 30-day retention cleanup
        with patch.dict(os.environ, {"Q4_PERF_DIR": tmp}, clear=False):
            il._cleaned = None
            for i in range(3):
                t = il.Trace("Qwen4-test")
                t.row.update(
                    status=200,
                    finish_reason="stop",
                    stream=True,
                    context_tokens=100 + i,
                    visible_ttft_ms=30.0 + i,
                )
                t.segment(
                    ["50", "2", "10", "6", "4", "3", "20.0", "3.0", "15.0", "0.5", "0.0"],
                    "25.0",
                    "40.0",
                    9,
                    f"{31.0 + i:.2f}",
                    ssd_restored=64,
                    ssd_written=1024,
                )
                t.finish()

            assert not (root / f"inference-{old_day}.jsonl").exists()
            assert (root / f"inference-{today}.jsonl").exists()
            assert pr.recent_tail(720, 0) == []
            tail = pr.recent_tail(720, 2)
            assert [r["context_tokens"] for r in tail] == [101, 102]
            tail4 = pr.recent_tail(720, 4)
            assert [r["context_tokens"] for r in tail4] == [512, 100, 101, 102]

        # Run status.py --perf and --last with NO ~/.hermes/qwen-turbo.key
        env = dict(os.environ, HOME=fake_home, Q4_PERF_DIR=tmp)
        repo = Path(__file__).resolve().parents[1]
        p_perf = subprocess.run(
            [sys.executable, str(repo / "status.py"), "--perf", "24"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "资源与GPU" in p_perf.stdout
        assert "峰值 33.00 GiB" in p_perf.stdout
        assert "Lookup 75.0%" in p_perf.stdout

        p_last = subprocess.run(
            [sys.executable, str(repo / "status.py"), "--last", "3"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "内存G" in p_last.stdout
        assert "33.00" in p_last.stdout


def test_agent_api_handler_tracing():
    try:
        import agent_api
    except ModuleNotFoundError:
        return

    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"Q4_PERF_DIR": tmp}, clear=False):
            il._cleaned = None
            # 1. Verify non-streaming leaves visible_ttft_ms as None while streaming sets both reasoning & visible
            t_nonstream = il.Trace(agent_api.MODEL)
            t_nonstream.row.update(stream=False, status=200, finish_reason="stop", context_tokens=20)
            t_nonstream.finish()

            # 2. Verify error(400) followed by ConnectionError preserves status=400 (not 499)
            h = object.__new__(agent_api.Handler)
            h.trace = il.Trace(agent_api.MODEL)
            h.started = False
            h.path = "/v1/chat/completions"
            h.headers = {"Content-Length": "2"}
            h.rfile = BytesIO(b"{}")
            h.auth = lambda: True

            def broken_send(*args, **kwargs):
                raise BrokenPipeError("client disconnected while reading 404")

            h.send_json = broken_send
            h.do_POST()

            rows = read_rows(tmp)
            assert len(rows) == 2
            assert rows[0]["visible_ttft_ms"] is None
            assert rows[1]["status"] == 404 and rows[1]["finish_reason"] == "error"


def test_request_clocks_and_speculation():
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, Q4_PERF_DIR=tmp):
        t = il.Trace("test")
        t.start = 100
        t.row.update(context_tokens=400, status=200, finish_reason="tool_calls")
        t.add_load_ms(1000)
        job = Job(range(400), 32, False, 0)
        t.jobs.append(job)
        job.start, job.first, job.wait, job.cached = 100.1, 101.5, 0.2, 400
        t.first_token(job)
        # A later yield must not be subtracted from the first-token clock.
        job.wait = 1.5
        job.generated = 8
        job.slices = 2
        t.segment("0 1 4 2 0 0 0 3 8 1".split(), 100, 20, 4, 30)
        t.segment("1 1 0 0 7 2 1 0 9 0".split(), 10, 30, 4, 31, is_resume=True)
        retry = Job(range(410), 24, False, 0)
        t.jobs.append(retry)
        retry.generated, retry.slices, retry.cached = 3, 1, 400
        t.segment("10 1 6 2 0 0 15 3 9 0".split(), 20, 10, 4, 31)
        t.finish()
        r, = read_rows(tmp)
        assert (r["model_ttft_ms"], r["engine_ttft_ms"], r["first_queue_ms"]) == (1500, 200, 200)
        assert (r["queue_ms"], r["load_ms"]) == (1500, 1000)
        assert (r["attempts"], r["slices"], r["resume_tokens"]) == (2, 3, 1)
        assert r["engine_tokens"] == 12 and r["discarded_tokens"] == 1
        assert r["decode_tokens"] == 9 and r["decode_tps"] == 150
        assert r["tokens_per_step"] == 3 and r["draft_acceptance"] == 0.4
        assert r["lookup_acceptance"] == round(2/7, 4)
        assert r["prefill_tps"] == 500 and pr.summary([r])["prefill"] == 500
        assert pr.summary([r])["ttft_p95"] == 1500


def test_corrupt_perf_does_not_interrupt_generation():
    worker = stub_worker()
    job = Job([1], 2, False, 0.0)
    worker.queue.active = job
    job.trace = il.Trace("test")
    job.trace.jobs.append(job)
    worker.lines = lambda heartbeat, check: iter([
        "TOK 7", "TOK 8",
        'PERF {"steps":',
        'DONE {"cached_tokens":0,"prefill_ms":5,"decode_ms":25,"avg_accept_len":1,"footprint_gib":31.5}',
    ])
    assert list(worker.generate(job, [1], 2, lambda: None)) == [7, 8]
    worker.stop.assert_not_called()
    assert worker.errors == 0 and worker.completed == 1 and worker.mem == 31.5
    with patch.object(il, "append") as append:
        job.trace.finish()
        row, = append.call_args.args
        assert row["perf_complete"] is False and row["decode_tps"] == 40


def test_perf_validation_and_replayed_images():
    fields = dict(
        prefill_tokens=10, steps=1, draft_proposed=4, draft_accepted=2,
        lookup_proposed=0, lookup_accepted=0, prefill_gpu_ms=5, draft_gpu_ms=1,
        verify_gpu_ms=2, rollback_gpu_ms=0, vision_ms=1,
    )
    for invalid in (dict(images_total=1), dict(steps=True), dict(steps=0.5), dict(steps=10**400)):
        trace = il.Trace("test")
        trace.segment(fields | invalid, 10, 25, 2, 30, ssd_written=32)
        with patch.object(il, "append"):
            trace.finish()
        row = trace.row
        assert row["perf_complete"] is False and row["steps"] == row["prefill_tokens"] == 0
        assert row["ssd_written_bytes"] == 32 and row["decode_tps"] == 40

    fields.update(images_total=2, images_skipped_by_kv=1, vision_encoder_calls=1,
                  vision_lru_hits=1, vision_gpu_encodes=0)
    trace = il.Trace("test")
    trace.segment(fields, 10, 25, 2, 30)
    trace.segment(fields, 10, 25, 2, 30, is_resume=True)
    with patch.object(il, "append"):
        trace.finish()
    row = trace.row
    assert row["perf_complete"] and row["images_total"] == 2 and row["images_skipped_by_kv"] == 1
    assert row["vision_encoder_calls"] == row["vision_lru_hits"] == 2
    assert row["prefill_gpu_ms"] == row["resume_gpu_ms"] == 5


def test_missing_counters_and_tail_boundaries():
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, Q4_PERF_DIR=tmp):
        for fields in (None, ["1"], "1 1 2 3 0 0 0 0 0 0".split()):
            t = il.Trace("test")
            t.segment(fields, 20, 50, 3, 31)
            t.finish()
        for row in read_rows(tmp):
            assert row["perf_complete"] is False
            assert row["draft_acceptance"] is None and row["decode_tps"] == 40
        data = [b"first", b"a"*65539, b"last"]
        assert list(pr._reverse_lines(BytesIO(b"\n".join(data)))) == data[::-1]
        path, = Path(tmp).glob("*.jsonl")
        assert path.stat().st_mode & 0o077 == 0


def test_ssd_restore_timing_separation():
    import contextlib
    import io

    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, Q4_PERF_DIR=tmp):
        il._cleaned = None
        t = il.Trace("Qwen4-test")
        t.row.update(status=200, finish_reason="stop", context_tokens=201000, stream=True)
        # 12-field PERF1: 4000ms SSD restore inside 4200ms prefill wall -> 200ms compute for 1000 tokens = 5000 tok/s
        t.segment(
            "1000 4 20 10 0 0 180.0 5.0 40.0 1.0 0.0 4000.0".split(),
            4200.0,
            100.0,
            11,
            32.0,
            ssd_restored=200000,
        )
        t.finish()

        # 11-field legacy PERF1 still works with ssd_restore_ms=0 (and its
        # untimed ssd_restored_tokens must not inflate cross-version ssd_restore_tps)
        t_old = il.Trace("Qwen4-test")
        t_old.row.update(status=200, finish_reason="stop", context_tokens=500, stream=True)
        t_old.segment(
            "500 2 10 5 0 0 80.0 3.0 20.0 0.5 0.0".split(),
            100.0,
            50.0,
            6,
            31.5,
            ssd_restored=500000,
        )
        t_old.finish()

        r_ssd, r_old = read_rows(tmp)
        assert r_ssd["perf_complete"] is True
        assert r_ssd["prefill_ms"] == 4200.0
        assert r_ssd["ssd_restore_ms"] == 4000.0
        assert r_ssd["prefill_active_ms"] == 200.0
        assert r_ssd["prefill_tps"] == 5000.0
        assert pr.summary([r_ssd])["prefill"] == 5000.0
        res = pr.resource_summary([r_ssd, r_old])
        assert res["ssd_restored_tokens"] == 700000
        assert res["ssd_restore_ms"] == 4000.0
        assert res["ssd_restore_tps"] == 50000.0

        assert r_old["perf_complete"] is True
        assert r_old["ssd_restore_ms"] == 0.0
        assert r_old["prefill_active_ms"] == 100.0
        assert r_old["prefill_tps"] == 5000.0

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pr.report(24)
        out = buf.getvalue()
        assert "SSD恢复 700,000 tok (4000.0 ms, 50,000 tok/s)" in out


def test_vision_perf1_counters():
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, Q4_PERF_DIR=tmp):
        il._cleaned = None
        t = il.Trace("Qwen4-test")
        t.row.update(status=200, finish_reason="stop", context_tokens=20000, images=2, stream=True)
        # 17-field PERF1: 120ms vision + 80ms ssd inside 400ms prefill -> 200ms compute for 1000 tokens = 5000 tok/s
        t.segment(
            "1000 4 20 10 0 0 180.0 5.0 40.0 1.0 120.0 80.0 2 1 1 0 1".split(),
            400.0,
            100.0,
            11,
            32.0,
            ssd_restored=19000,
        )
        t.finish()

        # Invalid vision counters (lru + gpu != calls) must flag perf_complete=False
        t_bad = il.Trace("Qwen4-test")
        t_bad.segment(
            "100 1 5 2 0 0 10.0 1.0 5.0 0.0 12.0 0.0 2 0 1 1 1".split(),
            50.0,
            20.0,
            2,
            31.0,
        )
        t_bad.finish()

        r_ok, r_bad = read_rows(tmp)
        assert r_ok["perf_complete"] is True
        assert r_ok["vision_ms"] == 120.0
        assert r_ok["images_total"] == 2
        assert r_ok["images_skipped_by_kv"] == 1
        assert r_ok["vision_encoder_calls"] == 1
        assert r_ok["vision_lru_hits"] == 0
        assert r_ok["vision_gpu_encodes"] == 1
        assert r_ok["prefill_active_ms"] == 200.0
        assert r_ok["prefill_tps"] == 5000.0
        assert r_bad["perf_complete"] is False


def test_json_control_frames_and_worker_config():
    assert parse_store_frame('{"enabled":true,"written_bytes":128,"restored_tokens":64,"errors":0}') == {
        "enabled": True,
        "written_bytes": 128,
        "restored_tokens": 64,
        "errors": 0,
    }
    assert parse_idle_frame('{"footprint_gib":31.25,"ok":false}') == (31.25, False)
    done = parse_done_frame('{"cached_tokens":10,"prefill_ms":12.5,"decode_ms":20.0,"avg_accept_len":2.5,"footprint_gib":31.2}')
    assert done["cached_tokens"] == 10 and done["footprint_gib"] == 31.2

    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(
            os.environ,
            {
                "Q4_CACHE_DIR": tmp,
                "Q4_CACHE_MIN": "512",
                "Q4_CACHE_STRIDE": "1024",
                "Q4_IDLE_STRIDE": "256",
                "Q4_IDLE_INT8": "1",
                "Q4_PERF_DIR": tmp,
            },
            clear=False,
        ):
            cfg = WorkerConfig.from_env()
            assert cfg.cache_dir == Path(tmp)
            assert cfg.cold_int8 is True
            assert cfg.cache_min == 512 and cfg.cache_stride == 1024 and cfg.idle_stride == 256
            env = cfg.subprocess_env(262144, cfg.state_dir)
            assert env["Q4_PERF_STATS"] == "1" and env["Q4_SLOT_METRICS"] == "1"
            assert env["Q4_SECONDARY_LIMIT"] == "262144"

            il._cleaned = None
            t = il.Trace("Qwen4-test")
            t.segment(
                dict(
                    prefill_tokens=100,
                    steps=2,
                    draft_proposed=10,
                    draft_accepted=8,
                    lookup_proposed=4,
                    lookup_accepted=3,
                    prefill_gpu_ms=10.0,
                    draft_gpu_ms=2.0,
                    verify_gpu_ms=12.0,
                    rollback_gpu_ms=0.5,
                    vision_ms=30.0,
                    ssd_restore_ms=20.0,
                    images_total=2,
                    images_skipped_by_kv=1,
                    vision_encoder_calls=1,
                    vision_lru_hits=0,
                    vision_gpu_encodes=1,
                ),
                100.0,
                50.0,
                5,
                32.5,
            )
            t.finish()

            t_null = il.Trace("Qwen4-test")
            t_null.segment(
                dict(
                    prefill_tokens=10,
                    steps=1,
                    draft_proposed=4,
                    draft_accepted=2,
                    lookup_proposed=0,
                    lookup_accepted=0,
                    prefill_gpu_ms=None,
                    draft_gpu_ms=1.0,
                    verify_gpu_ms=2.0,
                    rollback_gpu_ms=0.1,
                ),
                10.0,
                20.0,
                2,
                31.0,
            )
            t_null.finish()

            rows = read_rows(tmp)
            assert rows[0]["perf_complete"] is True and rows[0]["prefill_tps"] == 2000.0
            assert rows[1]["perf_complete"] is False and rows[1]["prefill_gpu_ms"] == 0.0

            # Explicit MEMORY/STORE handling in _run_slice updates slot_memory and trace without lines() side effects.
            w = stub_worker()
            tr = il.Trace("Qwen4-test")
            job = Job([1, 2, 3], 4, False, 0.0)
            job.trace = tr
            tr.jobs.append(job)
            mem_json = '{"active_slot":0,"score_bytes":1024,"pool_bytes":0,"slots":[{"slot":0,"tokens":3,"capacity_tokens":16,"kv_bytes":64,"packed_bytes":0,"snapshots":1,"snapshot_bytes":16,"transient":false}]}'
            w.lines = lambda heartbeat, check: iter([
                "SLOT 0",
                "TOK 7",
                "MEMORY " + mem_json,
                'STORE {"enabled":true,"written_bytes":2048,"restored_tokens":0,"errors":0}',
                'PERF {"prefill_tokens":3,"steps":1,"draft_proposed":2,"draft_accepted":1,"lookup_proposed":0,"lookup_accepted":0,"prefill_gpu_ms":4.0,"draft_gpu_ms":1.0,"verify_gpu_ms":2.0,"rollback_gpu_ms":0.2,"vision_ms":0.0,"ssd_restore_ms":0.0,"images_total":0,"images_skipped_by_kv":0,"vision_encoder_calls":0,"vision_lru_hits":0,"vision_gpu_encodes":0}',
                'DONE {"cached_tokens":0,"prefill_ms":5.0,"decode_ms":2.0,"avg_accept_len":1.0,"footprint_gib":31.50}',
            ])
            assert list(w.generate(job, [1, 2, 3], 4, lambda: None)) == [7]
            assert w.store["written_bytes"] == 2048
            assert w.mem == 31.50
            assert 0 in w.slot_memory.used
            assert tr.row["slot_memory"]["active_slot"] == 0


if __name__ == "__main__":
    test_request_clocks_and_speculation()
    test_corrupt_perf_does_not_interrupt_generation()
    test_perf_validation_and_replayed_images()
    test_missing_counters_and_tail_boundaries()
    test_fixed_schema_and_nan_safety()
    test_multislice_resume_store_deltas_and_vision()
    test_streaming_visible_ttft_and_retry_cache_rate()
    test_reverse_tail_retention_and_offline_status_cli()
    test_agent_api_handler_tracing()
    test_ssd_restore_timing_separation()
    test_vision_perf1_counters()
    test_json_control_frames_and_worker_config()
    print("All inference_log and status CLI tests passed")
