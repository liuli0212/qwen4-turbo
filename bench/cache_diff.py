"""Read-only comparison of two local v7 manifests. Emit counts only."""

from array import array
from hashlib import sha256
from pathlib import Path
import argparse
import struct


def read(path):
    if path.suffix != ".idx" or path.is_symlink() or path.stat().st_size > 3 * 1024**2:
        raise ValueError("Expected a v7 manifest")
    data = path.read_bytes()
    magic, count, _, groups = struct.unpack_from("<IIiI", data)
    if (
        magic != 0x34504751
        or not 256 <= count <= 524288
        or groups != (count + 1023) // 1024
        or len(data) != 48 + count * 4 + groups * 32 + 32
        or sha256(data[:-32]).digest() != data[-32:]
    ):
        raise ValueError("Invalid v7 manifest")
    return array("i", data[48 : 48 + 4 * count])


def compare(a, b):
    def prefix(i):
        return next(
            (k for k in range(i, min(len(a), len(b))) if a[k] != b[k]),
            min(len(a), len(b)),
        )

    def boundaries(seq):
        return [i for i, k in enumerate(seq) if k == 248045]

    x, y = boundaries(a), boundaries(b)
    print("tokens", len(a), len(b), "common prefix", prefix(0))
    if len(x) < 2 or len(y) < 2:
        return
    print("first message lengths", x[1], y[1])
    if prefix(0) == 9:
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
