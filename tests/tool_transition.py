"""Verify a change of function and argument after a prior tool call on Metal.

The transcript and tools are synthetic. No tool implementation is executed.
"""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_api import Decoder, Encoder, tool_boundary  # noqa: E402


def run():
    tools = []
    for name, key in [("get_record", "id"), ("get_invoice", "number")]:
        spec = dict(type="object", properties={key: dict(type="integer")},
                    required=[key], additionalProperties=False)
        tools.append(dict(type="function", function=dict(name=name, parameters=spec)))
    schemas = {tool["function"]["name"]: tool["function"] for tool in tools}
    enc = Encoder()
    old = dict(type="function", id="call_1",
               function=dict(name="get_record", arguments='{"id": 73}'))
    prior = [
        dict(role="system", content="Call the requested function once without commentary."),
        dict(role="user", content="Background:" + " test" * 2400 + "\nFetch record 73."),
        dict(role="assistant", content="", tool_calls=[old]),
        dict(role="tool", tool_call_id=old["id"], content='{"result": "OK"}'),
    ]
    cases = [("get_invoice", "number", 8961), ("get_record", "id", 80432)]
    requests = []
    for name, key, value in cases:
        prompt = f"Now call {name} with {key} equal to {value}."
        ids = enc.encode(prior + [dict(role="user", content=prompt)], tools, "off")
        anchor = tool_boundary(ids, False)
        assert anchor and 248058 in ids
        requests.append((ids, anchor))
    from native_session import Engine, GREEDY
    results = []
    with Engine(dict(os.environ, Q4_PERF_STATS="1", Q4_PERSIST="0"), 8192) as client:
        for ids, anchor in requests:
            results.append(client.generate(ids, 96, eos=True, anchor=anchor))
        h = client.open(ids, 96, GREEDY, anchor=anchor)
        ended, output = client.step(h)
        assert output == [248058]
        client.generate([33, 42])
        while not ended:
            ended, block = client.step(h)
            output.extend(block)
        results.append((output, client.close(h, True)))
        assert results[-1][0] == results[-2][0]
    cases.append(cases[-1])
    for (output, info), (name, key, value) in zip(results, cases, strict=True):
        decoder = Decoder(enc.tok, schemas, False)
        for token in output:
            decoder.push(token)
        assert info["perf"]["lookup_proposed"] and info["perf"]["draft_proposed"]
        assert not decoder.invalid and len(decoder.calls) == 1
        fn = decoder.calls[0]["function"]
        assert fn["name"] == name and json.loads(fn["arguments"]) == {key: value}
    print("Verified new function, changed arguments, anchored resume and fallback to DFlash")


if __name__ == "__main__":
    run()
