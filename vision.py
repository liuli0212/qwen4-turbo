"""Inline base64 image extraction and metadata caching (no network/path fetches)."""

import base64
from collections import OrderedDict
import hashlib
import math
import os
import threading

MAX_VISION_PATCHES = 32768
DEFAULT_MAX_PIXELS = 1048576
DEFAULT_MEDIUM_PIXELS = 262144
DEFAULT_LOW_PIXELS = 98304
MIN_VISION_PIXELS = 65536

IMAGE_META_LOCK = threading.Lock()
IMAGE_META_CACHE = OrderedDict()  # (sha256_bytes, max_pixels) -> (key_u64, gh, gw)
_IMAGE_META_MAX = 256


def _env_pixels(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(1024, min(DEFAULT_MAX_PIXELS * 4, val))


def _max_pixels_for_detail(detail):
    high = _env_pixels("Q4_VISION_MAX_PIXELS", DEFAULT_MAX_PIXELS)
    if detail == "low":
        return min(high, _env_pixels("Q4_VISION_LOW_PIXELS", DEFAULT_LOW_PIXELS))
    if detail == "medium":
        return min(high, _env_pixels("Q4_VISION_MEDIUM_PIXELS", DEFAULT_MEDIUM_PIXELS))
    if detail == "high":
        return high
    return min(high, _env_pixels("Q4_VISION_DEFAULT_PIXELS", high))


def _image_detail(part):
    u = part.get("image_url")
    detail = u.get("detail") if isinstance(u, dict) else None
    if detail is None:
        detail = part.get("detail")
    if detail is None:
        return "auto"
    if not isinstance(detail, str):
        raise ValueError("Invalid image detail")
    val = detail.strip().lower()
    if val not in ("auto", "low", "medium", "high"):
        raise ValueError("Unsupported image detail")
    return val


def _image_grid(width, height, max_pixels):
    """Size in 32px merged tiles, then return the 16px patch grid (h, w)."""
    budget = max_pixels // (32 * 32)
    if budget < 1:
        raise ValueError("Image patch budget exceeded")
    area = width * height
    target = min(max_pixels, max(MIN_VISION_PIXELS, area))
    scale = min(math.sqrt(target / area) / 32, 256 / max(width, height))
    rows, cols = (max(1, round(d * scale)) for d in (height, width))
    # Reduce the dimension that would round down first under a uniform
    # downscale. Keep square images square and at least one tile per axis.
    while rows * cols > budget:
        row_cut = (rows - 0.5) / height if rows > 1 else 0
        col_cut = (cols - 0.5) / width if cols > 1 else 0
        if row_cut >= col_cut:
            rows -= 1
        if col_cut >= row_cut:
            cols -= 1
    return 2 * rows, 2 * cols


def decode_image_u8(raw, max_pixels=None, target_grid=None):
    """Validate and decode inline PNG/JPEG/WebP bytes to single-frame uint8 patches."""
    import io
    import numpy as np
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 25000000 or max(image.size) > 100 * min(image.size):
                raise ValueError("Unsupported dimensions")
            orient = image.getexif().get(274, 1)
            swapped = orient in (5, 6, 7, 8)
            ew, eh = (image.height, image.width) if swapped else image.size
            if target_grid is not None:
                gh, gw = int(target_grid[0]), int(target_grid[1])
            else:
                cap = _max_pixels_for_detail("auto") if max_pixels is None else int(max_pixels)
                gh, gw = _image_grid(ew, eh, cap)
            if max(gw, gh) > 512 or gw <= 0 or gh <= 0 or (gw & 1) or (gh & 1):
                raise ValueError("Image patch budget exceeded")
            tw, th = gw * 16, gh * 16
            if image.format == "JPEG":
                image.draft("RGB", (th, tw) if swapped else (tw, th))
            if orient != 1:
                image = ImageOps.exif_transpose(image)
            if image.mode != "RGB":
                image = image.convert("RGB")
            if image.size != (tw, th):
                image = image.resize((tw, th), Image.Resampling.BICUBIC, reducing_gap=2.0)
            px = np.asarray(image, dtype=np.uint8)
    except (Image.DecompressionBombError, OSError) as e:
        raise ValueError("Invalid image") from e
    patches = np.ascontiguousarray(
        px.reshape(gh // 2, 2, 16, gw // 2, 2, 16, 3).transpose(0, 3, 1, 4, 2, 5, 6),
        dtype=np.uint8,
    )
    return gh, gw, patches


def materialize_missing_images(images):
    """Decode raw inline bytes into uint8 patch arrays when worker LRU misses."""
    materialized = []
    for key, gh, gw, payload in images:
        if isinstance(payload, (bytes, bytearray)):
            m_gh, m_gw, arr = decode_image_u8(payload, target_grid=(gh, gw))
            if (m_gh, m_gw) != (gh, gw):
                raise ValueError("Image dimensions changed")
            materialized.append((key, gh, gw, arr))
        else:
            materialized.append((key, gh, gw, payload))
    return materialized


def _image_parts(messages):
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                    yield part


def has_vision(messages):
    return next(_image_parts(messages), None) is not None


def image_bundle(messages):
    """Only decode inline image data. Never follow a URL or open a client path.

    Metadata for previously seen images is cached by (SHA256, max_pixels)
    (metadata only, never raw pixels) so historical turns skip PIL decode/resize
    and send 0-byte metadata headers unless the worker requests materialization
    via MISSING_IMAGE_DATA.
    """
    images = []
    patch_count = 0
    for part in _image_parts(messages):
        u = part.get("image_url") or part.get("url")
        url = u.get("url") if isinstance(u, dict) else u
        if (
            len(images) >= 8
            or not isinstance(url, str)
            or not url.startswith("data:image/")
        ):
            raise ValueError("Expected up to eight inline images")
        detail = _image_detail(part)
        max_pixels = _max_pixels_for_detail(detail)
        header, body = url.split(",", 1)
        if not header.endswith(";base64"):
            raise ValueError("Expected inline base64")
        raw = base64.b64decode(body, validate=True)
        digest = hashlib.sha256(raw).digest()
        cache_key = (digest, max_pixels)
        with IMAGE_META_LOCK:
            meta = IMAGE_META_CACHE.get(cache_key)
            if meta is not None:
                IMAGE_META_CACHE.move_to_end(cache_key)
        if meta is not None:
            key, gh, gw = meta
            payload = raw
        else:
            gh, gw, payload = decode_image_u8(raw, max_pixels=max_pixels)
            key = int.from_bytes(digest[:8], "little") or 1
        patch_count += gh * gw
        if patch_count > MAX_VISION_PATCHES:
            raise ValueError("Image patch budget exceeded")
        if meta is None:
            with IMAGE_META_LOCK:
                IMAGE_META_CACHE[cache_key] = (key, gh, gw)
                IMAGE_META_CACHE.move_to_end(cache_key)
                while len(IMAGE_META_CACHE) > _IMAGE_META_MAX:
                    IMAGE_META_CACHE.popitem(last=False)
        images.append((key, gh, gw, payload))
        part["type"] = "image_url"
    return images
