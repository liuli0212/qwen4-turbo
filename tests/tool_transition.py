"""Verify a change of function and argument after a prior tool call on Metal.

The transcript and tools are synthetic. No tool implementation is executed.
"""

import json
import os
from pathlib import Path
import subprocess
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
        requests.append(f"ANCHOR {anchor} 96 1 " + " ".join(map(str, ids)) + "\n")
    # Resume immediately after the opening tool token. Only BASE can tell
    # lookup that the token belongs to this generation despite the anchor.
    requests.append(f"BASE {len(ids)} ANCHOR {anchor} 95 1 " +
                    " ".join(map(str, ids + [248058])) + "\n")
    cases.append(cases[-1])
    env = os.environ.copy()
    env.pop("Q4_CACHE_DIR", None)
    result = subprocess.run([ROOT / "qwen4_turbo", "--agent", "--trace", "--max-seq", "8192"],
                            input="".join(requests), capture_output=True, text=True,
                            env=env, check=True, timeout=90)
    turns = result.stdout.split("DONE ")
    assert len(turns) == len(cases) + 1
    for i, (turn, (name, key, value)) in enumerate(zip(turns, cases)):
        decoder = Decoder(enc.tok, schemas, False)
        if i == len(cases) - 1:
            decoder.push(248058)
        proposals = []
        for line in turn.splitlines():
            if line.startswith("TOK "):
                decoder.push(int(line.split()[1]))
            if line.startswith("times "):
                proposals.append(line.endswith(" 0.000" * 7))
        # A budgeted neural draft follows the rejected lookup prefix.
        assert proposals[0] and not all(proposals)
        assert not decoder.invalid and len(decoder.calls) == 1
        fn = decoder.calls[0]["function"]
        assert fn["name"] == name and json.loads(fn["arguments"]) == {key: value}
    print("Verified new function, changed arguments, anchored resume and fallback to DFlash")


if __name__ == "__main__":
    run()
