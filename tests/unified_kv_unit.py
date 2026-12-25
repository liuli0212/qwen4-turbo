"""Unit tests for Unified Vision KV Python helpers (no Metal, no HTTP)."""

import base64
import hashlib
import io
import struct
import sys
from threading import Condition
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import agent_api as api  # noqa: E402
import cache_diff  # noqa: E402
from agent_api import image_bundle  # noqa: E402


def make_png_data_url(color, size=(256, 256)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def test_encode_prompt_template_stability():
    enc = api.Encoder()
    dummy_worker = SimpleNamespace(encoder=enc, encoding=threading.Lock())
    img1 = make_png_data_url((220, 40, 40), (512, 512))
    img2 = make_png_data_url((40, 40, 220), (512, 512))
    pol_low = SimpleNamespace(effort="low", task="chat")
    pol_off = SimpleNamespace(effort="off", task="chat")
    pol_high = SimpleNamespace(effort="high", task="chat")

    with patch.object(api, "worker", dummy_worker, create=True):
        # 1. Long session (~18k tokens): text -> +img1 -> +img2 with requested_effort="auto"
        #    Must keep template="high" across all three turns so the 18k KV prefix is preserved.
        long_sys = "system context block " * 6000
        base_msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "turn 1 text"},
            {"role": "assistant", "content": "turn 1 reply"},
        ]

        msgs_text = base_msgs + [{"role": "user", "content": "describe"}]
        ids_text, eff0, tmpl0 = api.encode_prompt(msgs_text, [], [], pol_low, "auto")
        assert len(ids_text) >= 16384
        assert tmpl0 == "high" and eff0 == "high"

        msgs_img1 = base_msgs + [
            {"role": "user", "content": [
                {"type": "text", "text": "look at img1"},
                {"type": "image_url", "image_url": {"url": img1}},
            ]}
        ]
        imgs1 = image_bundle(msgs_img1)
        assert len(imgs1) == 1
        ids_img1, eff1, tmpl1 = api.encode_prompt(msgs_img1, [], imgs1, pol_low, "auto")
        assert tmpl1 == "high" and eff1 == "high"

        msgs_img2 = msgs_img1 + [
            {"role": "assistant", "content": "that is red"},
            {"role": "user", "content": [
                {"type": "text", "text": "now look at img2"},
                {"type": "image_url", "image_url": {"url": img2}},
            ]},
        ]
        imgs2 = image_bundle(msgs_img2)
        assert len(imgs2) == 2
        ids_img2, eff2, tmpl2 = api.encode_prompt(msgs_img2, [], imgs2, pol_low, "auto")
        assert tmpl2 == "high" and eff2 == "high"

        assert lcp(ids_text, ids_img1) >= 16384, f"header flipped! lcp={lcp(ids_text, ids_img1)}"
        assert lcp(ids_img1, ids_img2) >= len(ids_img1) - 10, (
            f"img1->img2 prefix broke! lcp={lcp(ids_img1, ids_img2)} vs {len(ids_img1)}"
        )

        # 2. Crossing 16,384 ONLY via image_extra:
        #    Base text ~16,250 tokens (< 16384) -> template="off".
        #    Adding a 512x512 image (image_extra = 16*16 - 1 = 255) pushes effective_len >= 16384
        #    -> stable=True -> template="high", effort="off" (closes thinking with 248069).
        near_text = "alpha " * 16200
        m_short = [{"role": "user", "content": near_text}]
        ids_short, eff_s, tmpl_s = api.encode_prompt(m_short, [], [], pol_off, "auto")
        assert 16150 <= len(ids_short) < 16384
        assert tmpl_s == "off" and eff_s == "off"

        m_cross = [{"role": "user", "content": [
            {"type": "text", "text": near_text},
            {"type": "image_url", "image_url": {"url": img1}},
        ]}]
        imgs_c = image_bundle(m_cross)
        ids_cross, eff_c, tmpl_c = api.encode_prompt(m_cross, [], imgs_c, pol_off, "auto")
        assert len(ids_cross) >= 16384
        assert tmpl_c == "high" and eff_c == "off"
        assert ids_cross[-1] == 248069

        # Same prompt with explicit effort="high" shares the full prefix before the closing think token
        ids_high, _, tmpl_h = api.encode_prompt(m_cross, [], imgs_c, pol_high, "auto")
        assert tmpl_h == "high"
        assert lcp(ids_cross, ids_high) == len(ids_high)
    print("encode_prompt multimodal template stability passed")


def write_qgp5_idx(path: Path, ids, spans):
    pos = len(ids)
    groups = (pos + 1023) // 1024
    header = struct.pack(
        "<IIiII32s",
        0x35504751,   # QGP5
        pos,          # pos
        0,            # next
        groups,       # count (groups)
        len(spans),   # image_count
        b"\x00" * 32, # state digest
    )
    assert len(header) == 52
    body = bytearray(header)
    body.extend(struct.pack(f"<{pos}i", *ids))
    for sp in spans:
        body.extend(struct.pack("<QIIII", *sp))
    for g in range(groups):
        body.extend(hashlib.sha256(f"grp-{g}".encode()).digest())
    body.extend(hashlib.sha256(body).digest())
    path.write_bytes(bytes(body))


def test_cache_diff_qgp5():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        prefix = [10] * 100
        suffix = [20] * 160
        ids_a = prefix + [248053] + [248056] * 4 + [248054] + suffix
        span_a = (0x1111222233334444, 101, 4, 4, 0)
        span_b = (0x9999888877776666, 101, 4, 4, 0)
        write_qgp5_idx(p / "a.idx", ids_a, [span_a])
        write_qgp5_idx(p / "b.idx", ids_a, [span_b])
        write_qgp5_idx(p / "c.idx", [10] * 260, [])

        tok_a, spans_a = cache_diff.read(p / "a.idx")
        tok_b, spans_b = cache_diff.read(p / "b.idx")
        tok_c, spans_c = cache_diff.read(p / "c.idx")
        assert spans_a == [span_a] and spans_b == [span_b] and spans_c == []
        # Same tokens, same span geometry, different hash -> backtracks past 248053 to pos 100
        assert cache_diff.multimodal_prefix(tok_a, spans_a, tok_b, spans_b) == 100
        # Identical multimodal index -> full match
        assert cache_diff.multimodal_prefix(tok_a, spans_a, tok_a, spans_a) == len(ids_a)
        # Pure text vs multimodal -> matches prefix 100 tokens only
        assert cache_diff.multimodal_prefix(tok_a, spans_a, tok_c, spans_c) == 100

        # Leading image spans must stop at the first mismatch (0 of 2, not 1 of 2)
        import contextlib
        ids_2a = prefix + [248053] + [248056] * 4 + [248054, 99, 248053] + [248056] * 4 + [248054] + suffix
        sp_second = (0x5555666677778888, 108, 4, 4, 0)
        write_qgp5_idx(p / "two_a.idx", ids_2a, [span_a, sp_second])
        write_qgp5_idx(p / "two_b.idx", ids_2a, [span_b, sp_second])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cache_diff.compare(cache_diff.read(p / "two_a.idx"), cache_diff.read(p / "two_b.idx"))
        assert "matching leading image spans 0 of 2" in buf.getvalue(), buf.getvalue()
    print("bench/cache_diff.py QGP5 parsing & multimodal prefix passed")


def test_uint8_bundle_meta_cache_and_retry():
    import numpy as np
    from unittest.mock import Mock
    from native_client import NativeClient, VISION_MAGIC, VISION_FLAG_META, VISION_FLAG_UINT8
    from runtime import AgentRequestError, Job, Worker

    # Clear cache for deterministic test
    with api._IMAGE_META_LOCK:
        api._IMAGE_META_CACHE.clear()

    # 1. Three 1024x1024 images (~4096 patches each = ~12288 > old 8192 limit!) must succeed
    big_imgs = [make_png_data_url((40 * i, 100, 200), (1024, 1024)) for i in range(1, 4)]
    msgs3 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in big_imgs]}]
    b1 = image_bundle(msgs3)
    assert len(b1) == 3
    for key, gh, gw, payload in b1:
        assert isinstance(payload, np.ndarray) and payload.dtype == np.uint8
        assert payload.nbytes == gh * gw * 768
        assert gh * gw == 4096

    # 2. Second call with same 3 images hits _IMAGE_META_CACHE -> lazy raw bytes (0 PIL/NumPy work)
    b2 = image_bundle(msgs3)
    assert len(b2) == 3
    for (k1, gh1, gw1, _), (k2, gh2, gw2, p2) in zip(b1, b2):
        assert (k1, gh1, gw1) == (k2, gh2, gw2)
        assert isinstance(p2, bytes)

    # 3. Job.write_frame writes flags=0 (0 payload bytes) for lazy bytes, flags=1 for uint8 ndarray
    from array import array
    pipe_meta = io.BytesIO()
    job = Job([1, 2, 3], 4, False)
    job.write_frame(pipe_meta, array("i", [1, 2, 3]), array("i"), 4, b2)
    raw_meta = pipe_meta.getvalue()
    nl = raw_meta.index(b"\n") + 1
    body_meta = raw_meta[nl + 12:]
    assert struct.unpack_from("<II", body_meta, 0) == (VISION_MAGIC, 3)
    assert len(body_meta) == 8 + 3 * 24  # header + 3 x 24B metadata entries, ZERO payload bytes!
    for i in range(3):
        _, gt, gh, gw, flags = struct.unpack_from("<QIIII", body_meta, 8 + i * 24)
        assert (gt, gh, gw, flags) == (1, 64, 64, VISION_FLAG_META)

    # 4. Worker.generate transparently retries on ERR MISSING_IMAGE_DATA by materializing uint8
    w = Worker.__new__(Worker)
    w.client = NativeClient()
    w.client.proc = Mock(stdin=io.BytesIO(), poll=lambda: None)
    w.start = Mock()
    w.memory = {}
    w.store = {}
    w.mem = 0
    w.queue = Mock(cv=Condition())
    w.completed = w.stops = w.cancels = w.errors = 0
    w.recent = []

    seen_flags = []
    def fake_lines(heartbeat, check):
        w.client.proc.stdin.seek(0)
        frame = w.client.proc.stdin.read()
        w.client.proc.stdin.seek(0)
        w.client.proc.stdin.truncate()
        nl_i = frame.index(b"\n") + 1
        bundle = frame[nl_i + 12:]
        magic, cnt = struct.unpack_from("<II", bundle, 0)
        assert magic == VISION_MAGIC and cnt == 1
        _, _, gh, gw, flags = struct.unpack_from("<QIIII", bundle, 8)
        seen_flags.append((flags, len(bundle) - 32))
        if len(seen_flags) == 1:
            yield "ERR MISSING_IMAGE_DATA"
            return
        assert len(bundle) - 32 == gh * gw * 768
        yield "STARTED"
        yield "TOK 42"
        yield 'DONE {"cached_tokens":0,"prefill_ms":10,"decode_ms":5,"avg_accept_len":1.0,"footprint_gib":30.0}'

    w.lines = fake_lines
    out = list(w.generate(Job([1, 2, 3], 4, False), [1, 2, 3], 4, lambda: None, images=[b2[0]]))
    assert out == [42]
    assert seen_flags == [(VISION_FLAG_META, 0), (VISION_FLAG_UINT8, 4096 * 768)], seen_flags
    # A second miss must propagate. Never replay a request after visible output.
    for first, attempts in [([], 2), (["TOK 42"], 1)]:
        w.lines = Mock(side_effect=[first + ["ERR MISSING_IMAGE_DATA"], ["ERR MISSING_IMAGE_DATA"]])
        job = Job([1, 2, 3], 4, True)
        try:
            list(w.generate(job, [1, 2, 3], 4, lambda: None, images=[b2[0]]))
        except AgentRequestError as exc:
            assert str(exc) == "MISSING_IMAGE_DATA"
        else:
            raise AssertionError("Missing image error swallowed")
        assert w.lines.call_count == attempts
    print("2Q4V uint8 bundle, 32768 budget, metadata cache & MISSING_IMAGE_DATA retry passed")


def test_vision_detail_modes():
    import numpy as np
    from vision import MAX_VISION_PATCHES, _image_grid, materialize_missing_images

    with api._IMAGE_META_LOCK:
        api._IMAGE_META_CACHE.clear()

    tall_url = make_png_data_url((80, 120, 160), (1179, 2556))
    msg_low = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tall_url, "detail": "low"}}]}]
    msg_med = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tall_url, "detail": "medium"}}]}]
    msg_high = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tall_url, "detail": "high"}}]}]

    b_low = image_bundle(msg_low)
    b_med = image_bundle(msg_med)
    b_high = image_bundle(msg_high)
    _, gh_l, gw_l, p_l = b_low[0]
    _, gh_m, gw_m, p_m = b_med[0]
    _, gh_h, gw_h, p_h = b_high[0]
    assert isinstance(p_l, np.ndarray) and isinstance(p_m, np.ndarray) and isinstance(p_h, np.ndarray)
    assert gh_l * gw_l < gh_m * gw_m < gh_h * gw_h
    for gh, gw, cap in ((gh_l, gw_l, 98304), (gh_m, gw_m, 262144), (gh_h, gw_h, 1048576)):
        assert 0.8 * cap <= gh * gw * 256 <= cap
    for width, height in ((1024, 1024), (4000, 100), (100, 10000), (1, 1)):
        for cap in (1024, 1900, 98304, 262144, 1048576, 4194304):
            gh, gw = _image_grid(width, height, cap)
            assert gh * gw * 256 <= cap
            assert all(2 <= d <= 512 and d % 2 == 0 for d in (gh, gw))
            assert _image_grid(height, width, cap) == (gw, gh)
    # Rounding each phone screenshot up used to exceed the aggregate budget.
    batch = image_bundle([{"role": "user", "content": msg_high[0]["content"] * 8}])
    assert len(batch) == 8 and sum(h * w for _, h, w, _ in batch) <= MAX_VISION_PATCHES

    # Cache hit on detail="low" returns raw bytes; materialization preserves the low-res grid!
    b_low_hit = image_bundle(msg_low)
    assert isinstance(b_low_hit[0][3], bytes)
    mat = materialize_missing_images(b_low_hit)
    assert (mat[0][1], mat[0][2]) == (gh_l, gw_l)
    assert isinstance(mat[0][3], np.ndarray) and mat[0][3].nbytes == gh_l * gw_l * 768
    assert np.array_equal(mat[0][3], p_l)
    with patch.dict("os.environ", Q4_VISION_DEFAULT_PIXELS="98304"):
        auto = [{"role": "user", "content": [{"type": "input_image", "image_url": tall_url}]}]
        assert image_bundle(auto)[0][1:3] == (gh_l, gw_l)

    # Invalid detail raises ValueError
    bad = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tall_url, "detail": "ultra"}}]}]
    try:
        image_bundle(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported detail must raise ValueError")
    print("Vision detail modes (low/medium/high) & cache isolation passed")


if __name__ == "__main__":
    test_encode_prompt_template_stability()
    test_cache_diff_qgp5()
    test_uint8_bundle_meta_cache_and_retry()
    test_vision_detail_modes()
    print("All unified_kv_unit tests passed")
