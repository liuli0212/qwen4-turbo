"""Deterministic local regression for tool schemas. No tools are executed."""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_api import parse_call, Encoder, Decoder

schema = {
    "name": "save",
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "required": ["records", "code"],
        "properties": {
            "records": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {"id": {"type": "integer", "minimum": 1}},
                    "additionalProperties": False,
                },
            },
            "code": {"type": "string"},
        },
    },
}
schemas = {"save": schema}
code = "".join(f'print("item {i}</parameter>")\n' for i in range(400))
records = [dict(id=i + 1) for i in range(256)]


def render(values):
    return (
        "<function=save>\n<parameter=records>\n"
        + json.dumps(values)
        + "\n</parameter>\n<parameter=code>\n"
        + code
        + "\n</parameter>\n</function>"
    )


p = render(records)
assert json.loads(parse_call(p, schemas)["function"]["arguments"]) == dict(
    records=records, code=code
)
bad = [
    render([dict(id=0)]),
    render([dict(id=True)]),
    render([]),
    render([dict(id=8, hint="x")]),
    p.replace("function=save", "function=unchecked"),
    p.replace("parameter=records", "parameter=code"),
    p[:-27],
]
for x in bad:
    try:
        parse_call(x, schemas)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid call was accepted")
enc = Encoder()


def feed(call):
    d = Decoder(enc.tok, schemas, False)
    for token in enc.tok.encode(
        "<tool_call>" + call + "</tool_call>", add_special_tokens=False
    ).ids:
        d.push(token)
    return d


d = feed(render([dict(id=0)]))
assert not d.calls and d.invalid
d = feed(p)
assert not d.invalid and json.loads(d.calls[0]["function"]["arguments"])["code"] == code
print("Nested schemas, large JSON, multiline code and malformed arguments passed")
