import base64
import io
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from agent_api import MODEL

key = (Path.home() / ".hermes/qwen-turbo.key").read_text().strip()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
with (
    tempfile.TemporaryDirectory() as d,
    httpx.Client(
        base_url=f"http://127.0.0.1:{port}/v1",
        trust_env=False,
        timeout=90,
        headers={"Authorization": "Bearer " + key},
    ) as c,
):
    proc = subprocess.Popen(
        [sys.executable, root / "agent_api.py"],
        env=dict(os.environ, Q4_PORT=str(port), Q4_CACHE_DIR=d, Q4_PERSIST="0"),
        stdout=subprocess.DEVNULL,
    )

    def stats():
        return c.get("/metrics").raise_for_status().json()

    def post(content, **extra):
        body = dict(
            model=MODEL,
            messages=[dict(role="user", content=content)],
            max_tokens=extra.pop("max_tokens", 1),
            **extra,
        )
        r = c.post("/chat/completions", json=body).raise_for_status().json()
        u = r["usage"]
        if isinstance(content, list):
            return r["choices"][0]["message"]["content"].lower()
        return (
            u["prompt_tokens"],
            u["prompt_tokens_details"]["cached_tokens"],
            r["choices"][0]["finish_reason"],
        )

    try:
        for _ in range(50):
            try:
                stats()
                break
            except httpx.TransportError:
                time.sleep(0.2)
        prompts = [
            " warm" * 2050 + " Return 4.",
            " test" * 1300 + " Reply 7.",
            "Generate a short title.",
        ]
        lengths = [post(prompt)[0] for prompt in prompts]
        assert [r["slot"] for r in stats()["recent"][-3:]] == [0, 1, 2]
        for color in ("red", "blue", "red"):
            pic = io.BytesIO()
            Image.new("RGB", (288, 256), color).save(pic, "PNG")
            url = "data:image/png;base64," + base64.b64encode(pic.getvalue()).decode()
            answer = post(
                [
                    dict(type="image_url", image_url=dict(url=url)),
                    dict(
                        type="text",
                        text="What color is the image? Just the one English word.",
                    ),
                ],
                max_tokens=12,
            )
            assert color in answer, answer
        # Unified 3-slot layout: short vision requests land in slot 2 (short_chat)
        # and do NOT evict long text sessions in slots 0 and 1.
        assert all(r["slot"] == 2 for r in stats()["recent"][-3:])
        cached = [post(prompt)[1] for prompt in prompts[:2]]
        print("after images", lengths[:2], cached)
        assert lengths[:2] == cached
        v = Path(d) / "v8-test"
        v.mkdir()
        with (v / "test.kv").open("wb") as temp:
            temp.truncate(2**26)
        assert stats()["disk_gib"] == 0.06
        before = stats()
        print(
            "stop",
            post(
                "Print numbers from 1 to 100 separated by spaces.",
                stop="5",
                max_tokens=128,
            ),
        )
        after = stats()
        assert after["cancelled"] == before["cancelled"]
        assert after["completed"] == before["completed"] + 1
        assert after["stopped"] == before["stopped"] + 1
        assert after["recent"][-1]["stopped"]
        print(
            "cancel delta",
            after["cancelled"] - before["cancelled"],
            "completed delta",
            after["completed"] - before["completed"],
            "last",
            after["recent"][-1],
        )
    finally:
        proc.terminate()
        proc.wait(20)
