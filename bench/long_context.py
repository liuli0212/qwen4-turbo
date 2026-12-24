"""Measure incremental context growth, exact repeats and short follow-ups.

Run on a fresh local server with disk checkpoints disabled for a memory-only
comparison. The script never changes the server's settings. The synthetic
transcript is the same across servers, irrespective of their generated text.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_api import Encoder, MODEL


def workloads(encoder, max_k):
    source = "".join(
        f"Record {i}: subsystem {i%79} reported {i%251} events and {i%13} warnings, "
        f"status {('green', 'amber', 'blue')[i%3]}.\n" for i in range(28000)
    )
    tokens = encoder.data.encode(source, add_special_tokens=False).ids
    messages, start = [], 0
    for k, key in [(128, "K84"), (256, "T17"), (512, "N63")]:
        if k > max_k:
            break
        target = k * 1024 - 448
        count = target - len(encoder.encode(messages)) - 48 if messages else target - 64
        for _ in range(5):
            content = ("Here are more log entries.\n"
                       + encoder.data.decode(tokens[start:start+count])
                       + f"\nFinal batch code: {key}. Reply with only this final batch code.")
            request = messages + [dict(role="user", content=content)]
            n = len(encoder.encode(request))
            if n == target:
                break
            count += target - n
        if abs(n - target) >= 8:
            raise ValueError(f"Expected about {target} input tokens, got {n}")
        yield f"grow{k}", request, 16, key
        yield f"hit{k}", request, 16, key
        messages = request + [dict(role="assistant", content=key)]
        follow = dict(role="user", content="Print consecutive decimal numbers from 1 to 500 "
                      "separated by commas. No introduction.")
        yield f"follow{k}", messages + [follow], 128, None
        start += count


def run(client, messages, limit, ready=None, *, persist=False):
    body = dict(model=MODEL, temperature=0, messages=messages, max_tokens=limit,
                stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False), reasoning_effort="none")
    if not persist:
        body["q4_persist"] = False
    started, first, parts, usage = time.monotonic(), None, [], None
    finished = False
    with client.stream("POST", "/chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            if line[5:].strip() == "[DONE]":
                finished = True
                continue
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("tool_calls") or delta.get("reasoning_content"):
                    raise ValueError("Expected text only with thinking disabled")
                if delta.get("content"):
                    if first is None:
                        first = time.monotonic() - started
                        if ready is not None:
                            ready.set()
                    parts.append(delta["content"])
    total = time.monotonic() - started
    if not finished or not usage or first is None:
        raise ValueError("Incomplete event stream")
    text = "".join(parts)
    return text, dict(prompt=usage["prompt_tokens"], generated=usage["completion_tokens"],
                      cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      first_s=round(first, 4), total_s=round(total, 4),
                      digest=hashlib.sha256(text.encode()).hexdigest()[:16])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8317)
    parser.add_argument("--max-k", type=int, choices=(128, 256, 512), default=128)
    parser.add_argument("--ssd", action="store_true", help="Allow server SSD KV writes during benchmark")
    args = parser.parse_args()
    encoder = Encoder()
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/v1", headers=headers,
                      trust_env=False, timeout=1200) as client:
        run(client, [dict(role="user", content="Say OK.")], 12, persist=args.ssd)
        for label, messages, limit, key in workloads(encoder, args.max_k):
            text, row = run(client, messages, limit, persist=args.ssd)
            if key is not None:
                correct = text.strip() == key
            else:
                target = ",".join(map(str, range(1, 501)))
                correct = (row["generated"] == limit and bool(text.strip()) and
                           target.startswith(text.strip()))
            print(json.dumps(dict(label=label, correct=correct, **row)), flush=True)
            if not correct:
                raise ValueError(f"Unexpected output for {label}")


if __name__ == "__main__":
    main()
