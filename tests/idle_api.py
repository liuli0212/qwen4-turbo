"""Launch a private service, exercise the real idle timer and restart twice."""
from pathlib import Path
import os, socket, subprocess, sys, time, tempfile
from contextlib import contextmanager
from unittest.mock import patch
import httpx
from ssd_guard import require_ssd

root = Path(__file__).resolve().parents[1]
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
url = f"http://127.0.0.1:{port}"
key = (Path.home()/".hermes/qwen-turbo.key").read_text().strip()
client = httpx.Client(base_url=url, headers={"Authorization":"Bearer "+key},
                      trust_env=False,timeout=120)


@contextmanager
def service(tmp, *, persist=False):
    cmd = [sys.executable, root / "agent_api.py"]
    env = dict(os.environ, Q4_CACHE_DIR=tmp, Q4_PORT=str(port), Q4_SAVE_SECONDS="5")
    if persist:
        cmd.append("--persist")
        env["Q4_PERSIST"] = "1"
    else:
        cmd.append("--no-persist")
        env["Q4_PERSIST"] = "0"
    proc = subprocess.Popen(cmd, env=env)
    try:
        for _ in range(60):
            assert proc.poll() is None
            try:
                if client.get("/health").is_success and stats()["writes"]["ssd"]:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError("Service or SMART unavailable")
        yield
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def stats():
    return client.get("/v1/metrics").raise_for_status().json()


def post(action):
    return client.post("/v1/cache/"+action).raise_for_status().json()


def run(n):
    # Append real chat turns. Editing the previous user message in place
    # would invalidate its last KV page and the stable prompt boundary.
    messages = [dict(role="user", content=" s"*17000+" End.")]
    for start, end in ((17000,21500), (21500,21800)):
        if n >= end:
            messages += [dict(role="assistant", content="OK"),
                         dict(role="user",content=" s"*(end-start)+" End.")]
    result=client.post("/v1/chat/completions", json=dict(
        model="Qwen4-35B-A3B-oQ6e-mtp", temperature=0, max_tokens=1,
        messages=messages)).raise_for_status().json()
    return result["usage"]["prompt_tokens_details"]["cached_tokens"]


def auto_unload():
    env = dict(Q4_TRIM_SECONDS="5", Q4_UNLOAD_SECONDS="6", Q4_SLOT_IDLE_SECONDS="0")
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env), service(tmp):
        def ask():
            reply = client.post("/v1/chat/completions", json=dict(
                model="Qwen4-35B-A3B-oQ6e-mtp", temperature=0, max_tokens=3,
                messages=[dict(role="user", content="Reply 42.")]))
            return reply.raise_for_status().json()["choices"][0]["message"]

        assert not stats()["loaded"]
        first = ask()
        assert stats()["loaded"]
        for _ in range(20):
            time.sleep(1)
            if not stats()["loaded"]:
                break
        assert not stats()["loaded"]
        assert ask() == first and stats()["loaded"] and stats()["errors"] == 0
        print("Automatic unload and on-demand reload passed")


def main():
    auto_unload()
    require_ssd("idle_api SSD persistence test")
    with tempfile.TemporaryDirectory() as tmp:
        with service(tmp, persist=True):
            assert run(17000)==0
            a=post("flush")["writes"]
            # Cold prefill publishes both the aligned prefix and the turn boundary.
            positions = sorted(int(p.name.split("-")[0]) for p in Path(tmp).rglob("*.idx"))
            assert len(positions) == 2 and positions[0] == 16384 and positions[1] >= 17000, positions
            initial = a["cache"]["today_commits"]
            assert initial == len(positions)
            assert run(21500)>=17000
            assert post("flush")["writes"]["cache"]==a["cache"]
            for _ in range(23):
                if stats()["writes"]["cache"]["today_commits"] == initial + 1:
                    break
                time.sleep(1)
            b=post("flush")
            print("Automatic top-up", b["writes"]["cache"], flush=True)
            assert b["writes"]["cache"]["today_commits"] == initial + 1
            assert b["store"]["written_bytes"]==b["writes"]["cache"]["today_bytes"]
            run(21800)
            assert post("unload")["writes"]["cache"]==b["writes"]["cache"]
        with service(tmp, persist=True):
            assert stats()["writes"]["ssd"]["today_since"]==a["ssd"]["today_since"]
            reused=run(21800)
            assert 21500<=reused<21800
            c=post("save")["writes"]["cache"]
            assert c["today_commits"] == initial + 2 and c==post("save")["writes"]["cache"]
            assert post("trim")["writes"]["cache"]==c
        with service(tmp, persist=True):
            assert run(21800)>=21800
            assert post("unload")["writes"]["cache"]==c
            print("Scheduled save, forced save, unloading, restart and SMART baseline passed")


if __name__=="__main__":
    main()
