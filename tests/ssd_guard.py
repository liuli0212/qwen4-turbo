"""Opt-in guard for tests that write KV cache checkpoints to SSD.

By default tests do not write KV checkpoints to SSD. Pass ``--ssd`` (or
``--allow-ssd``) on the command line or set ``Q4_TEST_SSD=1`` to enable SSD
persistence for a test run. Pass ``--no-ssd`` to force SSD writes off even
when ``Q4_TEST_SSD=1`` is set in the environment.
"""

import os
import sys

SSD_FLAGS = ("--ssd", "--allow-ssd")


def ssd_allowed(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if "--no-ssd" in args:
        return False
    if any(flag in args for flag in SSD_FLAGS):
        return True
    return os.getenv("Q4_TEST_SSD") == "1"


def require_ssd(description="SSD KV persistence test", *, argv=None):
    if ssd_allowed(argv):
        return True
    print(
        f"[SSD guard] Skipping {description}: SSD writes are disabled by default. "
        "Pass --ssd (or set Q4_TEST_SSD=1) to enable.",
        flush=True,
    )
    sys.exit(0)


def ssd_env(base_env, cache_dir, **extra):
    env = dict(base_env, Q4_PERSIST="1", Q4_CACHE_DIR=str(cache_dir))
    env.update({k: str(v) for k, v in extra.items()})
    return env
