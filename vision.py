"""Inline base64 image extraction and metadata caching (no network/path fetches)."""

import base64
from collections import OrderedDict
import hashlib
import threading

MAX_VISION_PATCHES = 32768

IMAGE_META_LOCK = threading.Lock()
IMAGE_META_CACHE = OrderedDict()  # sha256_bytes -> (key_u64, gh, gw)
_IMAGE_META_MAX = 256


def decode_image_u8(raw):
    """Validate and decode inline PNG/JPEG/WebP bytes to single-frame uint8 patches."""
    import io
    import math
    import numpy as np
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 25000000 or max(image.size) > 100 * min(image.size):
                raise ValueError("Unsupported dimensions")
            image = ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, OSError) as e:
        raise ValueError("Invalid image") from e
    w, h = image.size
    scale = math.sqrt(min(1048576, max(65536, w * h)) / (w * h))
    gw, gh = [2 * max(1, round(d * scale / 32)) for d in (w, h)]
    if max(gw, gh) > 512:
        raise ValueError("Image patch budget exceeded")
    px = np.asarray(
        image.resize((gw * 16, gh * 16), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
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
            m_gh, m_gw, arr = decode_image_u8(payload)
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

    Metadata for previously seen images is cached by full SHA256 (metadata only,
    never raw pixels) so historical turns skip PIL decode/resize and send 0-byte
    metadata headers unless the worker requests materialization via MISSING_IMAGE_DATA.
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
        header, body = url.split(",", 1)
        if not header.endswith(";base64"):
            raise ValueError("Expected inline base64")
        raw = base64.b64decode(body, validate=True)
        digest = hashlib.sha256(raw).digest()
        with IMAGE_META_LOCK:
            meta = IMAGE_META_CACHE.get(digest)
            if meta is not None:
                IMAGE_META_CACHE.move_to_end(digest)
        if meta is not None:
            key, gh, gw = meta
            payload = raw
        else:
            gh, gw, payload = decode_image_u8(raw)
            key = int.from_bytes(digest[:8], "little") or 1
        patch_count += gh * gw
        if patch_count > MAX_VISION_PATCHES:
            raise ValueError("Image patch budget exceeded")
        if meta is None:
            with IMAGE_META_LOCK:
                IMAGE_META_CACHE[digest] = (key, gh, gw)
                IMAGE_META_CACHE.move_to_end(digest)
                while len(IMAGE_META_CACHE) > _IMAGE_META_MAX:
                    IMAGE_META_CACHE.popitem(last=False)
        images.append((key, gh, gw, payload))
        part["type"] = "image_url"
    return images
