"""Unit tests for default-off SSD persistence and test SSD write guards."""

import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import WorkerConfig
from native_client import NativeClient
from ssd_guard import ssd_allowed, ssd_env


def test_worker_config_defaults_off():
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "pages"
        ledger = Path(tmp) / "ledger"

        # Default: even with Q4_CACHE_DIR set, persistence stays off unless Q4_PERSIST=1.
        with patch.dict(os.environ, {"Q4_CACHE_DIR": str(cache)}, clear=True):
            cfg = WorkerConfig.from_env()
            assert cfg.persist is False
            cfg.prepare_cache_dir()
            assert not cache.exists()
            env = cfg.subprocess_env(ledger)
            assert env["Q4_PERSIST"] == "0"
            assert env["Q4_CACHE_MIN"] == "16384"
            assert "Q4_CACHE_DIR" not in env
            assert "Q4_WRITE_LEDGER" not in env

        with patch.dict(os.environ, {"Q4_CACHE_MIN": "2048"}, clear=True):
            cfg = WorkerConfig.from_env()
        assert cfg.subprocess_env(ledger)["Q4_CACHE_MIN"] == "2048"

        # Non-"1" values must not accidentally enable SSD writes.
        for val in ("", "0", "true", "yes", "2"):
            with patch.dict(os.environ, {"Q4_PERSIST": val, "Q4_CACHE_DIR": str(cache)}, clear=True):
                assert WorkerConfig.from_env().persist is False

        # Explicit Q4_PERSIST=1 enables SSD persistence and creates cache_dir.
        with patch.dict(os.environ, {"Q4_PERSIST": "1", "Q4_CACHE_DIR": str(cache)}, clear=True):
            cfg = WorkerConfig.from_env()
            assert cfg.persist is True
            cfg.prepare_cache_dir()
            assert cache.is_dir()
            env = cfg.subprocess_env(ledger)
            assert env["Q4_PERSIST"] == "1"
            assert env["Q4_CACHE_DIR"] == str(cache)
            assert env["Q4_WRITE_LEDGER"] == str(ledger)


def test_native_client_persist_flag():
    client = NativeClient(binary="/fake/qwen4_turbo")
    with (patch("native_client.subprocess.Popen") as popen, patch("native_client.select.poll"),
          patch.object(NativeClient, "_receive", return_value=b"2 3 65536")):
        client.spawn(65536, {"Q4_PERSIST": "0"}, persist=False)
        assert popen.call_args[0][0] == ["/fake/qwen4_turbo", "--agent", "--max-seq", "65536"]

        client.spawn(65536, {"Q4_PERSIST": "1"}, persist=True)
        assert popen.call_args[0][0] == [
            "/fake/qwen4_turbo", "--agent", "--max-seq", "65536", "--persist"
        ]


def test_ssd_guard_helper():
    with patch.dict(os.environ, {}, clear=True):
        assert ssd_allowed([]) is False
        assert ssd_allowed(["--ssd"]) is True
        assert ssd_allowed(["--allow-ssd"]) is True
        assert ssd_allowed(["--ssd", "--no-ssd"]) is False

    with patch.dict(os.environ, {"Q4_TEST_SSD": "1"}, clear=True):
        assert ssd_allowed([]) is True
        assert ssd_allowed(["--no-ssd"]) is False

    with patch.dict(os.environ, {"Q4_TEST_SSD": "0"}, clear=True):
        assert ssd_allowed([]) is False

    env = ssd_env({"FOO": "1"}, "/tmp/cache", Q4_CACHE_MIN=1024)
    assert env == {"FOO": "1", "Q4_PERSIST": "1", "Q4_CACHE_DIR": "/tmp/cache", "Q4_CACHE_MIN": "1024"}


if __name__ == "__main__":
    test_worker_config_defaults_off()
    test_native_client_persist_flag()
    test_ssd_guard_helper()
    print("Default-off SSD persistence, --persist flag and test SSD guard passed")
