"""End-to-end Metal & HTTP verification for Unified Vision KV Cache (design §6.3)."""

import base64
import io
import json
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from agent_api import MODEL  # noqa: E402
import cache_diff  # noqa: E402
from ssd_guard import require_ssd  # noqa: E402

KEY = (Path.home() / ".hermes/qwen-turbo.key").read_text().strip()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def png_url(rgb, size=(288, 256)):
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ApiServer:
    def __init__(self, cache_dir, perf_dir, extra_env=None):
        self.port = free_port()
        self.perf_dir = Path(perf_dir)
        self.seen_rows = self._count_rows()
        env = dict(
            os.environ,
            Q4_PORT=str(self.port),
            Q4_PERSIST="1",
            Q4_CACHE_DIR=str(cache_dir),
            Q4_PERF_DIR=str(perf_dir),
            Q4_CACHE_MIN="256",
            Q4_CACHE_STRIDE="1024",
            Q4_IDLE_STRIDE="1024",
            Q4_CACHE_MAX_GB="2",
            Q4_IDLE_INT8="1",
        )
        if extra_env:
            env.update(extra_env)
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "agent_api.py")],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            trust_env=False,
            timeout=180,
            headers={"Authorization": "Bearer " + KEY},
        )
        for _ in range(150):
            if self.proc.poll() is not None:
                raise RuntimeError(f"agent_api exited early: {self.proc.stderr.read()}")
            try:
                self.client.get("/metrics").raise_for_status()
                return
            except httpx.TransportError:
                time.sleep(0.2)
        raise RuntimeError("agent_api failed to become ready")

    def _read_rows(self):
        rows = []
        for p in sorted(self.perf_dir.glob("inference-*.jsonl")):
            for line in p.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def _count_rows(self):
        return len(self._read_rows())

    def metrics(self):
        return self.client.get("/metrics").raise_for_status().json()

    def last_row(self):
        for _ in range(50):
            rows = self._read_rows()
            if len(rows) > self.seen_rows:
                self.seen_rows = len(rows)
                return rows[-1]
            time.sleep(0.05)
        raise RuntimeError("Timed out waiting for inference_log row")

    def maintenance(self, op):
        return self.client.post(f"/cache/{op}").raise_for_status().json()

    def chat(self, messages, max_tokens=16):
        body = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "none",
        }
        r = self.client.post("/chat/completions", json=body).raise_for_status().json()
        text = r["choices"][0]["message"]["content"]
        usage = r["usage"]
        row = self.last_row()
        row["slot"] = self.metrics()["memory"]["active_slot"]
        row["cached_tokens"] = usage["prompt_tokens_details"]["cached_tokens"]
        assert row["initial_cached_tokens"] == row["cached_tokens"]
        return text, usage, row

    def close(self):
        self.client.close()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def make_vision_bundle(img_hash, gh, gw, fill_u8=160, meta_only=False):
    gt = 1
    flags = 0 if meta_only else 1
    header = struct.pack("<IIQIIII", 0x56345132, 1, img_hash, gt, gh, gw, flags)
    if meta_only:
        return header
    payload = bytes([fill_u8]) * (gt * gh * gw * 768)
    return header + payload


def test_direct_worker_protocol_and_vision_lru():
    """Verify invalid JOB/HOLD errors do not disturb cached slots, and vision LRU keys on full grid."""
    with tempfile.TemporaryDirectory() as cache_dir:
        proc = subprocess.Popen(
            [str(ROOT / "qwen4_turbo"), "--agent", "--max-seq", "4096"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=dict(os.environ, Q4_CACHE_DIR=cache_dir, Q4_PERSIST="0", Q4_PERF_STATS="1"),
        )
        try:
            deadline = time.monotonic() + 120
            startup = bytearray(b"\n")
            while b"\nREADY\n" not in startup:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                    proc.kill()
                    raise TimeoutError("Metal worker did not report READY within 120 seconds")
                chunk = proc.stdout.read1(4096)
                if not chunk:
                    raise RuntimeError("Metal worker exited before READY")
                startup.extend(chunk)

            def cmd(s, binary_payload=b""):
                proc.stdin.write((s + "\n").encode() + binary_payload)
                proc.stdin.flush()
                lines = []
                while True:
                    raw = proc.stdout.readline()
                    if not raw:
                        raise RuntimeError("worker exited")
                    line = raw.decode().strip()
                    lines.append(line)
                    if line.startswith(("DONE ", "ERR ", "IDLE ")):
                        return lines

            # Seed the first free slot
            prompt = " ".join(["100"] * 1200)
            out1 = cmd(f"S 1 0 0 1 0 -1 {prompt}")
            assert any(l == "STARTED" for l in out1), out1

            # Invalid JOB/HOLD headers and legacy R/PIN must error cleanly
            for bad in (
                "HOLD 1,2,3,4 S 1 0 0 1 0 -1 1 2 3",
                "JOB 5 HOLD 5 S 1 0 0 1 0 -1 1 2 3",
                "PIN 1 R 0 S 1 0 0 1 0 -1 1 2 3",
                "R 3 S 1 0 0 1 0 -1 1 2 3",
            ):
                out_err = cmd(bad)
                assert any(l.startswith("ERR ") for l in out_err), (bad, out_err)

            # Cached prefix must remain completely intact and reusable
            out2 = cmd(f"S 1 0 0 1 0 -1 {prompt} 101")
            assert any(l == "STARTED" for l in out2), out2
            done2 = next(l for l in out2 if l.startswith("DONE "))
            cached2 = json.loads(done2[5:])["cached_tokens"]
            assert cached2 >= 1200, (cached2, out2)

            # Vision LRU grid-key checks + 0-byte metadata-only skip & MISSING_IMAGE_DATA isolation
            def run_synth_img(img_hash, gh, gw, marker_tok, meta_only=False, expect_err=None):
                bundle = make_vision_bundle(img_hash, gh, gw, meta_only=meta_only)
                n_pads = (gh // 2) * (gw // 2)
                toks = [marker_tok, 248053] + [248056] * n_pads + [248054, 42]
                tok_bytes = struct.pack(f"<{len(toks)}i", *toks)
                hdr = f"S 1 1 0 1 0 -1 @{len(toks)}"
                out = cmd(hdr, tok_bytes + bundle)
                if expect_err:
                    assert any(expect_err in l for l in out), (expect_err, out)
                    return None
                assert not any(l.startswith("ERR ") for l in out), out
                perf = json.loads(next(l for l in out if l.startswith("PERF "))[5:])
                return {
                    "images_total": perf["images_total"],
                    "images_skipped": perf["images_skipped_by_kv"],
                    "calls": perf["vision_encoder_calls"],
                    "lru_hits": perf["vision_lru_hits"],
                    "gpu_encodes": perf["vision_gpu_encodes"],
                }

            h = 0xCAFEBABE12345678
            # Unseen image sent as metadata-only (0 bytes) must return ERR MISSING_IMAGE_DATA cleanly
            run_synth_img(h, 16, 16, 500, meta_only=True, expect_err="ERR MISSING_IMAGE_DATA")
            # 16x16 first time (uint8 single-frame) -> GPU encode
            m1 = run_synth_img(h, 16, 16, 501)
            assert (m1["calls"], m1["lru_hits"], m1["gpu_encodes"]) == (1, 0, 1), m1
            # Same hash, same area (64 pads), different shape 8x32 -> MUST miss LRU and GPU encode!
            m2 = run_synth_img(h, 8, 32, 502)
            assert (m2["calls"], m2["lru_hits"], m2["gpu_encodes"]) == (1, 0, 1), m2
            # Same hash, different area (72 pads) 16x18 -> MUST NOT error, MUST GPU encode!
            m3 = run_synth_img(h, 16, 18, 503)
            assert (m3["calls"], m3["lru_hits"], m3["gpu_encodes"]) == (1, 0, 1), m3
            # Repeat 16x16 and 8x32 as 0-byte metadata-only -> BOTH must hit VisionEncoder LRU!
            m4 = run_synth_img(h, 16, 16, 504, meta_only=True)
            assert (m4["calls"], m4["lru_hits"], m4["gpu_encodes"]) == (1, 1, 0), m4
            m5 = run_synth_img(h, 8, 32, 505, meta_only=True)
            assert (m5["calls"], m5["lru_hits"], m5["gpu_encodes"]) == (1, 1, 0), m5
        finally:
            proc.stdin.close()
            proc.wait(timeout=15)
    print("Direct worker PIN/R/slot error isolation & vision LRU grid keys passed")


def main():
    red = png_url((230, 20, 20))
    blue = png_url((20, 20, 230))
    green = png_url((20, 200, 20))

    # Seed the first slot with a text history before appending images.
    long_ctx = "context block alpha beta gamma delta " * 320
    msgs_t1 = [
        {"role": "system", "content": long_ctx},
        {"role": "user", "content": "Acknowledge with OK."},
    ]
    msgs_t2 = msgs_t1 + [
        {"role": "assistant", "content": "OK"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": red}},
                {"type": "text", "text": "What single color is this image? Reply with one word."},
            ],
        },
    ]
    extra_ctx = "followup notes section one two three four " * 180
    msgs_t3 = msgs_t2 + [
        {"role": "assistant", "content": "Red"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": blue}},
                {
                    "type": "text",
                    "text": extra_ctx + "\nWhat single color is this second image? Reply with one word.",
                },
            ],
        },
    ]
    msgs_t4 = msgs_t3 + [
        {"role": "assistant", "content": "Blue"},
        {"role": "user", "content": "What was the first image's color? Reply with one word."},
    ]
    # Same-size different image (blue instead of red) at the exact same position as Turn 2
    msgs_t2_swap = msgs_t1 + [
        {"role": "assistant", "content": "OK"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": blue}},
                {"type": "text", "text": "What single color is this image? Reply with one word."},
            ],
        },
    ]

    require_ssd("unified_vision_kv SSD persistence test")
    with tempfile.TemporaryDirectory() as cache_dir, tempfile.TemporaryDirectory() as perf_dir:
        # Phase A: Multi-turn RAM reuse, vision skip, short vision isolation, SSD flush, collision, PACK+restore
        with ApiServer(cache_dir, perf_dir) as srv:
            ans1, u1, r1 = srv.chat(msgs_t1, max_tokens=8)
            assert r1["slot"] == 0, r1
            assert r1["cached_tokens"] == 0 and r1["images_total"] == 0
            assert r1["perf_complete"] is True
            t1_prompt = u1["prompt_tokens"]
            print(f"[T1 text] slot={r1['slot']} prompt={t1_prompt} cached={r1['cached_tokens']}")

            ans2, u2, r2 = srv.chat(msgs_t2, max_tokens=8)
            assert r2["slot"] == 0, r2
            assert "red" in ans2.lower(), f"Expected red, got {ans2!r}"
            assert r2["cached_tokens"] >= t1_prompt - 16, r2
            assert r2["images_total"] == 1
            assert r2["images_skipped_by_kv"] == 0
            assert r2["vision_encoder_calls"] == 1
            assert r2["vision_gpu_encodes"] == 1
            assert r2["vision_lru_hits"] == 0
            assert r2["perf_complete"] is True
            t2_prompt = u2["prompt_tokens"]
            print(f"[T2 +red] slot={r2['slot']} prompt={t2_prompt} cached={r2['cached_tokens']} ans={ans2!r}")

            ans3, u3, r3 = srv.chat(msgs_t3, max_tokens=8)
            assert r3["slot"] == 0, r3
            assert "blue" in ans3.lower(), f"Expected blue, got {ans3!r}"
            assert r3["cached_tokens"] >= t2_prompt - 16, r3
            assert r3["images_total"] == 2
            assert r3["images_skipped_by_kv"] == 1, r3
            assert r3["vision_encoder_calls"] == 1, r3
            assert r3["vision_gpu_encodes"] == 1, r3
            assert r3["vision_lru_hits"] == 0, r3
            assert r3["perf_complete"] is True
            t3_prompt = u3["prompt_tokens"]
            print(f"[T3 +blue] slot={r3['slot']} prompt={t3_prompt} cached={r3['cached_tokens']} skipped={r3['images_skipped_by_kv']} ans={ans3!r}")

            # Short vision request (like Hermes vision_analyze) -> use the next free slot, preserving slot 0
            ans_short, _, r_short = srv.chat(
                [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": green}},
                        {"type": "text", "text": "What single color is this image? One word."},
                    ],
                }],
                max_tokens=8,
            )
            assert r_short["slot"] == 1, f"Expected short vision in slot 1, got {r_short}"
            assert "green" in ans_short.lower(), f"Expected green, got {ans_short!r}"
            print(f"[Short vision] slot={r_short['slot']} ans={ans_short!r}")

            # Turn 4 (pure text follow-up on 2-image session) -> slot 0 intact, BOTH images skipped!
            ans4, u4, r4 = srv.chat(msgs_t4, max_tokens=8)
            assert r4["slot"] == 0, r4
            assert "red" in ans4.lower(), f"Expected red recall from KV, got {ans4!r}"
            assert r4["cached_tokens"] >= t3_prompt - 16, r4
            assert r4["images_total"] == 2
            assert r4["images_skipped_by_kv"] == 2, r4
            assert r4["vision_encoder_calls"] == 0, r4
            assert r4["vision_ms"] == 0.0, r4
            print(f"[T4 followup] slot={r4['slot']} cached={r4['cached_tokens']} skipped={r4['images_skipped_by_kv']} ans={ans4!r}")

            # Flush multimodal session to SSD v8 (QGP5) and verify with bench/cache_diff.py
            srv.maintenance("flush")
            idx_files = list(Path(cache_dir).rglob("*.idx"))
            assert idx_files, "Expected v8 QGP5 .idx files after FLUSH"
            assert any("v8-" in p.parent.name for p in idx_files), idx_files
            parsed_spans = [len(cache_diff.read(p)[1]) for p in idx_files]
            assert max(parsed_spans) == 2, f"Expected 2-image QGP5 manifest, got spans={parsed_spans}"
            print(f"[SSD v8 flush] {len(idx_files)} manifests, max_spans={max(parsed_spans)}")

            # Same-size different-image collision check (blue swapped in where red was in T2):
            # Must truncate before red image, NOT reuse red KV, and hit vision LRU for blue!
            ans_swap, _, r_swap = srv.chat(msgs_t2_swap, max_tokens=8)
            assert "blue" in ans_swap.lower(), f"Red bled into swapped blue image! got {ans_swap!r}"
            assert r_swap["images_total"] == 1
            assert r_swap["images_skipped_by_kv"] == 0, r_swap
            assert r_swap["vision_encoder_calls"] == 1, r_swap
            assert r_swap["vision_lru_hits"] == 1, r_swap
            assert r_swap["vision_gpu_encodes"] == 0, r_swap
            print(f"[Same-size swap] slot={r_swap['slot']} cached={r_swap['cached_tokens']} lru_hits={r_swap['vision_lru_hits']} ans={ans_swap!r}")

            # Real INT8 PACK (>= 16,384 tokens, packed_bytes > 0) + direct SSD overwrite WITHOUT TRIM:
            # 1. Run a >17,500-token multimodal session and FLUSH to SSD.
            # 2. Rewind the selected slot to a >=16,500-token prefix (still >= 16,384 so PACK actually compresses it).
            # 3. Call PACK and assert packed_bytes > 0.
            # 4. Replay the >17,500-token multimodal session directly over the packed slot (no TRIM!)
            #    and verify SSD restores >=17,000 tokens, skips the image, and matches greedy output.
            pack_prefix = "packing test block one two three four five six seven eight " * 1500
            msgs_pack_short = [
                {"role": "system", "content": pack_prefix},
                {"role": "user", "content": "Say OK."},
            ]
            msgs_pack_long = msgs_pack_short + [
                {"role": "assistant", "content": "OK"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": red}},
                        {
                            "type": "text",
                            "text": extra_ctx + "\nWhat color is this image? Reply with one word.",
                        },
                    ],
                },
            ]
            ans_pack_long, u_pl, r_pl = srv.chat(msgs_pack_long, max_tokens=8)
            assert u_pl["prompt_tokens"] >= 17500, u_pl
            assert "red" in ans_pack_long.lower(), ans_pack_long
            pack_slot = r_pl["slot"]
            srv.maintenance("flush")

            # Rewind that slot to ~16,500-token prefix (still >= 16,384 so pack_idle() compresses it)
            _, u_ps, r_ps = srv.chat(msgs_pack_short, max_tokens=4)
            assert u_ps["prompt_tokens"] >= 16400 and r_ps["slot"] == pack_slot, (u_ps, r_ps)
            pack_info = srv.maintenance("pack")
            packed_bytes = pack_info["memory"]["slots"][pack_slot]["packed_bytes"]
            assert packed_bytes > 0, pack_info["memory"]

            # Replay long multimodal prompt directly over the INT8-packed slot (NO TRIM!)
            ans_pack_ssd, _, r_pack_ssd = srv.chat(msgs_pack_long, max_tokens=8)
            assert ans_pack_ssd == ans_pack_long, f"Real PACK+SSD mismatch: {ans_pack_ssd!r} vs {ans_pack_long!r}"
            assert r_pack_ssd["ssd_restored_tokens"] >= 17000, r_pack_ssd
            assert r_pack_ssd["images_skipped_by_kv"] == 1, r_pack_ssd
            print(
                f"[Real PACK+SSD (no TRIM)] packed_bytes={packed_bytes} "
                f"ssd_restored={r_pack_ssd['ssd_restored_tokens']} skipped={r_pack_ssd['images_skipped_by_kv']} "
                f"ans={ans_pack_ssd!r}"
            )

        # Phase B: Full server restart -> SSD v8 multimodal restore + greedy equivalence
        with ApiServer(cache_dir, perf_dir) as srv2:
            ans3_ssd, _, r3_ssd = srv2.chat(msgs_t3, max_tokens=8)
            assert ans3_ssd == ans3, f"Restart SSD greedy mismatch: {ans3_ssd!r} vs {ans3!r}"
            assert r3_ssd["ssd_restored_tokens"] > 0, r3_ssd
            assert r3_ssd["cached_tokens"] > 0, r3_ssd
            assert r3_ssd["images_total"] == 2
            assert r3_ssd["images_skipped_by_kv"] >= 1, r3_ssd
            assert r3_ssd["perf_complete"] is True
            print(f"[Restart SSD T3] ssd_restored={r3_ssd['ssd_restored_tokens']} skipped={r3_ssd['images_skipped_by_kv']} ans={ans3_ssd!r}")

        # Phase C: Cold recompute with Q4_PERSIST=0 -> exact greedy match, zero SSD files,
        # plus 3 x 1024x1024 images (> old 8192 patch budget) & TRIM + MISSING_IMAGE_DATA auto-retry
        with tempfile.TemporaryDirectory() as empty_cache:
            with ApiServer(empty_cache, perf_dir, extra_env={"Q4_PERSIST": "0"}) as srv3:
                ans3_cold, _, r3_cold = srv3.chat(msgs_t3, max_tokens=8)
                assert ans3_cold == ans3, f"Cold greedy mismatch: {ans3_cold!r} vs {ans3!r}"
                assert r3_cold["cached_tokens"] == 0, r3_cold
                assert r3_cold["images_total"] == 2
                assert r3_cold["images_skipped_by_kv"] == 0, r3_cold
                assert r3_cold["vision_gpu_encodes"] == 2, r3_cold
                assert list(Path(empty_cache).rglob("*.idx")) == []
                assert list(Path(empty_cache).rglob("*.kv")) == []
                print(f"[Cold Q4_PERSIST=0 T3] gpu_encodes={r3_cold['vision_gpu_encodes']} ans={ans3_cold!r}")

                # 3 x 1024x1024 images (12,288 patches > old 8,192 cap) + unload/reload MISSING_IMAGE_DATA retry
                hd_r = png_url((230, 20, 20), (1024, 1024))
                hd_g = png_url((20, 200, 20), (1024, 1024))
                hd_b = png_url((20, 20, 230), (1024, 1024))
                msgs_3hd = [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": hd_r}},
                        {"type": "image_url", "image_url": {"url": hd_g}},
                        {"type": "image_url", "image_url": {"url": hd_b}},
                        {"type": "text", "text": "What color is the third image? Reply with one word."},
                    ],
                }]
                ans_3hd, _, r_3hd = srv3.chat(msgs_3hd, max_tokens=8)
                assert "blue" in ans_3hd.lower(), ans_3hd
                assert r_3hd["images_total"] == 3 and r_3hd["vision_gpu_encodes"] == 3, r_3hd
                # Unload worker (clears worker KV + VisionEncoder LRU while Python _IMAGE_META_CACHE stays warm)
                # -> next call sends 0-byte metadata first, hits MISSING_IMAGE_DATA, auto-materializes uint8 & succeeds!
                srv3.maintenance("unload")
                ans_3hd_retry, _, r_3hd_retry = srv3.chat(msgs_3hd, max_tokens=8)
                assert ans_3hd_retry == ans_3hd, (ans_3hd_retry, ans_3hd)
                assert r_3hd_retry["images_total"] == 3 and r_3hd_retry["vision_gpu_encodes"] == 3, r_3hd_retry
                print(f"[3x1M-px + unload MISSING_IMAGE_DATA auto-retry] ans={ans_3hd_retry!r}")

    # Phase D: Direct worker protocol error isolation & vision LRU grid keys
    test_direct_worker_protocol_and_vision_lru()
    print("ALL UNIFIED VISION KV END-TO-END TESTS PASSED")


if __name__ == "__main__":
    main()
