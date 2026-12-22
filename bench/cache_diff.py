"""Read-only comparison of two local v8 manifests. Emit counts and span metadata only."""

from array import array
from hashlib import sha256
from pathlib import Path
import argparse
import struct

HEADER_SIZE = 52
SPAN_SIZE = 24
MAX_IMAGES = 8
MAGIC_QGP5 = 0x35504751


def read(path):
    if path.suffix != ".idx" or path.is_symlink() or path.stat().st_size > 3 * 1024**2:
        raise ValueError("Expected a v8 manifest")
    data = path.read_bytes()
    if len(data) < HEADER_SIZE + 32:
        raise ValueError("Invalid v8 manifest")
    magic, count, _, groups, image_count = struct.unpack_from("<IIiII", data)
    expected_size = HEADER_SIZE + count * 4 + image_count * SPAN_SIZE + groups * 32 + 32
    if (
        magic != MAGIC_QGP5
        or not 256 <= count <= 524288
        or groups != (count + 1023) // 1024
        or image_count > MAX_IMAGES
        or len(data) != expected_size
        or sha256(data[:-32]).digest() != data[-32:]
    ):
        raise ValueError("Invalid v8 manifest")
    tokens = array("i", data[HEADER_SIZE : HEADER_SIZE + 4 * count])
    spans = []
    off = HEADER_SIZE + 4 * count
    for _ in range(image_count):
        h, start, gh, gw, pad = struct.unpack_from("<QIIII", data, off)
        spans.append((h, start, gh, gw, pad))
        off += SPAN_SIZE
    return tokens, spans


def multimodal_prefix(tok_a, img_a, tok_b, img_b):
    common = next(
        (k for k in range(min(len(tok_a), len(tok_b))) if tok_a[k] != tok_b[k]),
        min(len(tok_a), len(tok_b)),
    )
    i = 0
    while i < len(img_a) and i < len(img_b):
        a, b = img_a[i], img_b[i]
        a_end = a[1] + (a[2] // 2) * (a[3] // 2)
        if a[1] >= common and b[1] >= common:
            break
        if a != b:
            common = min(common, a[1], b[1])
            break
        if a_end > common:
            common = a[1]
            break
        i += 1
    if i < len(img_a) and img_a[i][1] < common:
        common = min(common, img_a[i][1])
    if i < len(img_b) and img_b[i][1] < common:
        common = min(common, img_b[i][1])
    if common > 0 and tok_a[common - 1] == 248053 and (
        (i < len(img_a) and img_a[i][1] == common)
        or (i < len(img_b) and img_b[i][1] == common)
    ):
        common -= 1
    return common


def compare(old_data, new_data):
    a, spans_a = old_data
    b, spans_b = new_data

    def prefix(i):
        return next(
            (k for k in range(i, min(len(a), len(b))) if a[k] != b[k]),
            min(len(a), len(b)),
        )

    def boundaries(seq):
        return [i for i, k in enumerate(seq) if k == 248045]

    tok_common = prefix(0)
    mm_common = multimodal_prefix(a, spans_a, b, spans_b)
    x, y = boundaries(a), boundaries(b)
    print(
        "tokens", len(a), len(b),
        "images", len(spans_a), len(spans_b),
        "common prefix", mm_common,
    )
    if mm_common != tok_common:
        print("token-only common prefix", tok_common)
    if spans_a or spans_b:
        matched_spans = 0
        for u, v in zip(spans_a, spans_b):
            if u != v:
                break
            matched_spans += 1
        print("matching leading image spans", matched_spans, "of", max(len(spans_a), len(spans_b)))
    if len(x) < 2 or len(y) < 2:
        return
    print("first message lengths", x[1], y[1])
    if tok_common == 9:
        after = prefix(10)
        if after < min(len(a), len(b)):
            print("next differing position (1-based)", after + 1)
    pairs = list(zip(x[1:], x[2:], y[1:], y[2:]))
    print(
        "equal subsequent complete messages",
        sum(a[i:j] == b[k:end] for i, j, k, end in pairs),
        "of",
        len(pairs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    compare(read(args.old), read(args.new))
