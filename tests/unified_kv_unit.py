"""Unit tests for Unified Vision KV Python helpers (no Metal, no HTTP)."""

import base64
import hashlib
import io
import struct
import sys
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


if __name__ == "__main__":
    test_encode_prompt_template_stability()
    test_cache_diff_qgp5()
    print("All unified_kv_unit tests passed")
