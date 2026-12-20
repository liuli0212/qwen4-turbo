"""Reject the first tool group locally and verify HTTP retry and follow-up reuse.
No function is dispatched. Run with the same Python environment as agent_api.py.
"""

import json
import os
import secrets
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_api as api

tool = dict(
    type="function",
    function=dict(
        name="get_record",
        description="Look up the record by id.",
        parameters=dict(
            type="object",
            properties=dict(id=dict(type="integer")),
            required=["id"],
            additionalProperties=False,
        ),
    ),
)
messages = [
    dict(role="system", content="You are a helpful assistant."),
    dict(
        role="user",
        content=" z" * 3000 + " Use get_record to fetch id 73 and return its code.",
    ),
]
parse = api.parse_call


def reject_once(raw, schemas):
    if checked.call_count == 1:
        raise ValueError("Injected rejection for a single tool group")
    return parse(raw, schemas)


with (
    tempfile.TemporaryDirectory() as tmp,
    patch.dict(os.environ, Q4_CACHE_DIR=tmp, Q4_PERSIST="0"),
    ThreadingHTTPServer(("127.0.0.1", 0), api.Handler) as srv,
):
    api.worker = api.Worker(api.Encoder())
    srv.bearer = ("Bearer " + secrets.token_hex(24)).encode()
    t = threading.Thread(target=srv.serve_forever)
    t.start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            headers={"Authorization": srv.bearer},
            trust_env=False,
            timeout=120,
        ) as c:

            def post(choice):
                return (
                    c.post(
                        "/chat/completions",
                        json=dict(
                            model=api.MODEL,
                            messages=messages,
                            tools=[tool],
                            tool_choice=choice,
                            max_tokens=192,
                        ),
                    )
                    .raise_for_status()
                    .json()
                )

            with patch.object(api, "parse_call", side_effect=reject_once) as checked:
                r = post("required")
                assert checked.call_count == 2
            usage = r["usage"]
            original, retry = api.worker.info()["recent"]
            assert usage["initial_prompt_tokens"] == original["prompt"]
            assert usage["initial_cached_tokens"] == original["cached"]
            assert usage["prompt_tokens"] == original["prompt"] + retry["prompt"]
            msg = r["choices"][0]["message"]
            (call,) = msg["tool_calls"]
            assert json.loads(call["function"]["arguments"]) == {"id": 73}
            messages.extend(
                [
                    msg,
                    dict(
                        role="tool", tool_call_id=call["id"], content='{"code":"K27"}'
                    ),
                ]
            )
            r = post("auto")
            assert "K27" in r["choices"][0]["message"]["content"]
            a, b, cached = api.worker.info()["recent"]
            assert b["cached"] == cached["cached"] >= a["prompt"] - 32
            assert api.worker.invalid_calls == 1
            print(
                "first, retry cached, follow-up cached",
                a["prompt"],
                b["cached"],
                cached["cached"],
            )
    finally:
        srv.shutdown()
        t.join()
        api.worker.stop()
