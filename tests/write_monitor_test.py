"""Synthetic local clock, controller counters and a temporary cache ledger."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from write_monitor import WriteMonitor


def test_usage():
    with TemporaryDirectory() as work:
        base = Path(work)
        (base/"writes-2026-12-18.log").write_text("123 1\n")
        (base/"writes-2026-12-19.log").write_text("250 0\n10 1\n10 1\n")
        def sample(date, units):
            # Fresh instances simulate service restarts.
            now = datetime.fromisoformat(date)
            m = WriteMonitor(base)
            m.update(dict(units=units,wear_percent=1,warning=0,media_errors=0), now)
            return m.summary(now)
        assert sample("2026-12-18T20:00",10)["ssd"]["today_bytes"] == 0
        a = sample("2026-12-19T01:00",12)
        assert a["ssd"]["month_bytes"] == 1024000 and a["ssd"]["today_bytes"] == 0
        assert a["cache"] == dict(today_bytes=270,month_bytes=393,today_commits=2,incomplete=False)
        assert sample("2026-12-19T09:00",16)["ssd"]["today_bytes"] == 2048000
        b = sample("2027-01-01T00:01",18)
        assert b["ssd"]["month_bytes"] == b["cache"]["month_bytes"] == 0
        assert sample("2027-01-02T00:02",1)["ssd"]["month_bytes"] == 0
        before = {p.name:p.read_bytes() for p in base.iterdir()}
        for step in ("fsync", "replace"):
            with patch("write_monitor.os." + step, side_effect=OSError("simulated")):
                try:
                    sample("2027-01-03T00:01", 2)
                except OSError:
                    pass
                else:
                    raise AssertionError("expected a failed update")
                assert {p.name:p.read_bytes() for p in base.iterdir()} == before
        print("Byte totals, service restart, midnight, month and counter reset passed")


if __name__ == "__main__":
    test_usage()
