"""Run existing network tests only on a dedicated loopback process."""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import os
import sys
from idle_api import service, port

root = Path(__file__).resolve().parent
with TemporaryDirectory() as tmp, service(tmp):
    for case in ("api_regression", "decode_queue", "parallel_clients", "disconnect"):
        subprocess.run(
            [sys.executable, root / (case + ".py")],
            env=dict(os.environ, Q4_PORT=str(port)),
            check=True,
            timeout=180,
        )
