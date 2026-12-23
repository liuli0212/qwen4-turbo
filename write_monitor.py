"""Read-only NVMe sampler and daily sums from native cache write records."""
from datetime import datetime
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time


class WriteMonitor:
    def __init__(self, directory):
        self.root = Path(directory)
        self.device = None
        self.base = self.root / "smart-start.json"
        self.failed = False
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            self.failed = True

    def update(self, reading, now):
        # One baseline file replacement a day. A missing first part of a day
        # or month is labelled with the actual first sample time in the UI.
        stamp = now.isoformat(timespec="seconds")
        total = reading["units"] * 512000
        old = {}
        try:
            old = json.loads(self.base.read_text())
        except (OSError, ValueError):
            pass
        if not isinstance(old, dict):
            old = {}
        baselines = {}
        for period, width in (("day", 10), ("month", 7)):
            start = old.get(period)
            if (not isinstance(start, list) or len(start) != 2
                    or not isinstance(start[0], str) or start[0][:width] != stamp[:width]
                    or not isinstance(start[1], int) or not 0 <= start[1] <= total):
                start = [stamp, total]
            baselines[period] = start
        if old != baselines:
            f = tempfile.NamedTemporaryFile(mode="w", dir=self.root, delete=False)
            try:
                with f:
                    json.dump(baselines, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(f.name, self.base)
            finally:
                Path(f.name).unlink(missing_ok=True)
        self.device = dict(sampled=stamp, lifetime_bytes=total,
                           today_bytes=total-baselines["day"][1],
                           month_bytes=total-baselines["month"][1],
                           today_since=baselines["day"][0], month_since=baselines["month"][0],
                           wear_percent=reading["wear_percent"],
                           warning=reading["warning"], media_errors=reading["media_errors"])

    def poll(self):
        while True:
            try:
                output = subprocess.check_output(
                    [Path(__file__).with_name("ssd_health")],
                    stderr=subprocess.DEVNULL, timeout=5)
                self.update(json.loads(output), datetime.now().astimezone())
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
                self.device = None
            time.sleep(60)

    def summary(self, now=None):
        day = (now or datetime.now().astimezone()).date().isoformat()
        today = month = count = 0
        failed = self.failed
        try:
            for f in self.root.glob(f"writes-{day[:7]}-??.log"):
                if f.is_symlink():
                    continue
                current = f.name == f"writes-{day}.log"
                with f.open("rb") as rows:
                    for row in rows:
                        if not row.endswith(b"\n"):
                            continue
                        try:
                            size, n = map(int, row.split())
                            if size < 0 or n < 0:
                                raise ValueError()
                        except ValueError:
                            failed = True
                            continue
                        month += size
                        if current:
                            today += size
                            count += n
        except OSError:
            failed = True
        device = self.device
        if device and device["sampled"][:10] != day:
            device = None
        return dict(cache=dict(today_bytes=today, month_bytes=month,
                               today_commits=count, incomplete=failed),
                    ssd=device)
