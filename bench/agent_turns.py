"""Time a local OpenAI-compatible server on synthetic, sequential tool calls.

Pass an API key in OPENAI_API_KEY. No tools run. Only times and counts are logged.
"""

import argparse
import json
import os
import time
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "Qwen4-35B-A3B-oQ6e-mtp"
TOOL = {
    "type": "function",
    "function": {
        "name": "get_record",
        "description": "Fetch one record by its integer id.",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": False,
        },
    },
}


def benchmark(post, model=MODEL):
    def request(messages, **extra):
        body = dict(model=model, messages=messages, max_tokens=96, temperature=0,
                    chat_template_kwargs={"enable_thinking": False}, reasoning_effort="none",
                    stream=False, **extra)
        start = time.perf_counter()
        response = post(body)
        return response, round((time.perf_counter() - start) * 1000, 2)

    request([dict(role="user", content="Say OK.")])
    messages = [
        dict(role="system", content="Use get_record exactly once per request. No commentary."),
        dict(role="user", content="Background data:" + " abc" * 4096 + "\nFetch record 73."),
    ]
    rows = []
    for i, padding in enumerate([0, 80, 150, 300, 700, 150, 300, 700, 150, 300, 700]):
        record = 73 + i
        if i:
            result = {"id": record - 1, "data": " xyz" * padding}
            messages.append(dict(role="tool", tool_call_id=call_id, name="get_record",
                                 content=json.dumps(result)))
            messages.append(dict(role="user", content=f"Now fetch record {record}."))
        response, ms = request(messages, tools=[TOOL])
        choice = response["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            raise ValueError(f"Expected exactly one call on turn {i + 1}")
        fn = calls[0]["function"]
        if fn["name"] != "get_record" or json.loads(fn["arguments"]) != {"id": record}:
            raise ValueError(f"Incorrect function or argument on turn {i + 1}")
        usage = response["usage"]
        rows.append(dict(turn=i + 1, padding=padding, ms=ms, prompt=usage["prompt_tokens"],
                         generated=usage["completion_tokens"],
                         cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")))
        # Use a canonical transcript for identical subsequent requests across servers.
        call_id = f"call_{record}"
        fn = dict(name="get_record", arguments=json.dumps({"id": record}))
        messages.append(dict(role="assistant", content="", tool_calls=[
            dict(id=call_id, type="function", function=fn)]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8317)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    client = build_opener(ProxyHandler({}))
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def post(body):
        req = Request(url, data=json.dumps(body).encode(), headers=headers)
        with client.open(req, timeout=240) as resp:
            return json.load(resp)

    rows = benchmark(post, args.model)
    print(json.dumps({
        "turns": rows,
        "total_ms": round(sum(r["ms"] for r in rows), 2),
        "followup_ms": round(sum(r["ms"] for r in rows[1:]), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
