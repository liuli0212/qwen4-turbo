"""XML tool call parsing, JSON Schema validation, streaming decoder, and retry helpers."""

from functools import lru_cache
import json
import re
import uuid

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from tokenizers.decoders import DecodeStream

from tokens import (
    END_TOKENS,
    IM_START_TOKEN_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
)

_MAX_TOOLS = 512
_ASSISTANT_PREFIX = [74455, 198]  # "assistant\n"
_SYSTEM_PREFIX = [8678, 198]      # "system\n"

_FUNC_RE = re.compile(
    r"\s*<function=([^<>\n]+)>\s*(.*?)(?:</function>)?\s*", re.S
)
_PARAM_RE = re.compile(
    r"\s*<parameter=([^<>\n]+)>\r?\n?(.*?)\r?\n?</parameter>(?=\s*(?:<parameter=|\Z))",
    re.S,
)

_JSON_TYPE_NAMES = {
    str: "string",
    int: "integer",
    bool: "boolean",
    float: "number",
    dict: "object",
    list: "array",
    type(None): "null",
}


class RequestError(ValueError):
    """Validation failure with a message safe to return to the client."""


def _coerce_param(val, schema_prop):
    kind = schema_prop.get("type") if isinstance(schema_prop, dict) else None
    if not kind and isinstance(schema_prop, dict) and "anyOf" in schema_prop:
        types = [
            t.get("type")
            for t in schema_prop["anyOf"]
            if isinstance(t, dict) and t.get("type")
        ]
        kind = types if types else None
    if kind and kind != "string" and not (isinstance(kind, list) and "string" in kind):
        try:
            return json.loads(val)
        except ValueError:
            low = val.strip().lower()
            if kind == "boolean" or (isinstance(kind, list) and "boolean" in kind):
                if low == "true":
                    return True
                if low == "false":
                    return False
            raise
    return val


@lru_cache(maxsize=256)
def _check_cached_schema(encoded):
    # Only successful definition checks are memoized. parse_call still
    # validates every set of arguments against the current request.
    Draft202012Validator.check_schema(json.loads(encoded))


def check_tool_schema(params):
    encoded = json.dumps(params, separators=(",", ":"))
    if len(encoded) <= 16384:
        _check_cached_schema(encoded)
    else:
        Draft202012Validator.check_schema(params)


def parse_call(body, schemas):
    match = _FUNC_RE.fullmatch(body)
    if not match:
        raise ValueError("Malformed tool call")
    name = match[1].strip()
    if name not in schemas:
        raise ValueError(f"Unknown tool '{name[:64]}'")
    remaining = match[2]
    schema = schemas[name].get("parameters") or {}
    props = schema.get("properties", {})
    args = {}
    while remaining.strip():
        param = _PARAM_RE.match(remaining)
        if not param:
            raise ValueError(f"Malformed parameter in '{name[:64]}'")
        key, val = param.group(1).strip(), param.group(2)
        if key in args or (
            key not in props and schema.get("additionalProperties") is False
        ):
            raise ValueError(f"Invalid parameter '{key[:64]}' for '{name[:64]}'")
        try:
            args[key] = _coerce_param(val, props.get(key, {}))
        except ValueError as exc:
            raise ValueError(f"Invalid JSON value for '{name[:64]}.{key[:64]}'") from exc
        remaining = remaining[param.end() :]
    for k, v in args.items():
        spec = props.get(k, {})
        types = spec.get("type", [])
        if isinstance(types, str):
            types = [types]
        if not types and "anyOf" in spec:
            types = [a["type"] for a in spec["anyOf"] if isinstance(a.get("type"), str)]
        actual = _JSON_TYPE_NAMES[type(v)]
        if (
            types
            and actual not in types
            and not (actual == "integer" and "number" in types)
        ):
            raise ValueError(f"Invalid type for '{name[:64]}.{k[:64]}' (got {actual})")
        if "enum" in spec and v not in spec["enum"]:
            raise ValueError(f"Invalid enum for '{name[:64]}.{k[:64]}'")
    missing = sorted(set(schema.get("required", [])) - set(args))
    if missing:
        raise ValueError(
            f"Missing required argument {', '.join(m[:64] for m in missing[:4])} for '{name[:64]}'"
        )
    # Validate nested arrays, objects, numeric bounds and union alternatives.
    # An empty registry prevents network lookup of external schema references.
    try:
        Draft202012Validator(schema, registry=Registry()).validate(args)
    except Exception as exc:
        raise ValueError(f"Arguments violate schema for '{name[:64]}'") from exc
    return dict(
        id="call_" + uuid.uuid4().hex[:24],
        type="function",
        function=dict(
            name=name, arguments=json.dumps(args, ensure_ascii=False, allow_nan=False)
        ),
    )


def request_tools(req):
    choice = req.get("tool_choice") or "auto"
    tools = req.get("tools") or []
    if choice == "none":
        tools = []
    elif isinstance(choice, dict) and choice.get("type") == "function":
        name = (choice.get("function") or {}).get("name")
        tools = [t for t in tools if (t.get("function") or {}).get("name") == name]
        if not tools:
            raise RequestError(f"Unknown tool_choice function: {name}")
    elif choice not in ("auto", "required"):
        raise RequestError("Unsupported tool_choice")

    if len(tools) > _MAX_TOOLS:
        raise RequestError("Invalid tool count or message list")
    required = choice == "required" or isinstance(choice, dict)
    if required and not tools:
        raise RequestError("A tool is required but none were supplied")
    schemas = {t["function"]["name"]: t["function"] for t in tools}
    if len(schemas) != len(tools) or any(not isinstance(k, str) or not k for k in schemas):
        raise RequestError("Supply unique named functions")
    for spec in schemas.values():
        params = spec.get("parameters")
        if params is None:
            continue
        if not isinstance(params, dict):
            raise RequestError("Invalid tool parameter schema")
        try:
            check_tool_schema(params)
        except SchemaError as exc:
            raise RequestError("Invalid tool parameter JSON Schema") from exc
    return tools, schemas, required


def tool_boundary(ids, required):
    # Retain the common im_start before any ephemeral instructions. With
    # tool_choice=required the next turn omits the forced system message.
    if len(ids) < 128:
        return 0
    markers = (i for i in range(len(ids) - 1, -1, -1) if ids[i] == IM_START_TOKEN_ID)
    start = next(markers, -1)
    if start < 0 or ids[start + 1 : start + 3] != _ASSISTANT_PREFIX:
        return 0
    if required:
        start = next(markers, -1)
        if start < 0 or ids[start + 1 : start + 3] != _SYSTEM_PREFIX:
            return 0
    return start + 1


def repair_input(messages, reason=None):
    # Preserve the original dialogue and its cached prefix on a retry.
    prefix = f"Previous tool call failed ({reason}). " if reason else ""
    repair = dict(
        role="system",
        content=(
            prefix
            + "Return one valid native XML function call, no prose. Use only the listed functions. "
            "Include all required parameters. Encode nested parameters as strict JSON."
        ),
    )
    return [*messages, repair]


class Decoder:
    __slots__ = (
        "tok",
        "stream",
        "schemas",
        "thinking",
        "stops",
        "max_stop",
        "hold",
        "stopped",
        "body",
        "calls",
        "invalid",
        "error",
        "_parse_call",
    )

    def __init__(self, tok, schemas, thinking, stops=None, *, call_parser=None):
        self.tok = tok
        self.stream = DecodeStream(skip_special_tokens=False)
        self.schemas = schemas
        self.thinking = thinking
        self.stops = [s for s in (stops or []) if s]
        self.max_stop = max((len(s) for s in self.stops), default=0)
        self.hold = ""
        self.stopped = False
        self.body = None
        self.calls = []
        self.invalid = False
        self.error = None
        self._parse_call = call_parser or parse_call

    def _emit_text(self, text):
        if not text:
            return None
        if self.thinking or not self.stops:
            return {"reasoning_content" if self.thinking else "content": text}
        buf = self.hold + text
        earliest = -1
        for s in self.stops:
            idx = buf.find(s)
            if idx != -1 and (earliest == -1 or idx < earliest):
                earliest = idx
        if earliest != -1:
            self.stopped = True
            self.hold = ""
            out = buf[:earliest]
            return {"content": out} if out else None
        keep = max(self.max_stop - 1, 0)
        if keep and len(buf) > keep:
            out, self.hold = buf[:-keep], buf[-keep:]
            return {"content": out}
        elif not keep:
            self.hold = ""
            return {"content": buf}
        self.hold = buf
        return None

    def flush(self):
        if self.hold and not self.stopped:
            out, self.hold = self.hold, ""
            return {"content": out}
        self.hold = ""
        return None

    def push(self, token):
        if token in END_TOKENS:
            return self.flush()
        if self.body is not None:
            if token != TOOL_CALL_CLOSE_ID:
                self.body.append(token)
                return None
            raw = self.tok.decode(self.body, skip_special_tokens=False)
            self.body = None
            try:
                self.calls.append(self._parse_call(raw, self.schemas))
            except (ValueError, TypeError, OverflowError) as exc:
                self.invalid = True
                if self.error is None:
                    self.error = str(exc) or type(exc).__name__
                return None
            return None
        if token == THINK_CLOSE_ID:
            self.thinking = False
            return None
        if token == THINK_OPEN_ID:
            self.thinking = True
            return None
        if token == TOOL_CALL_OPEN_ID and not self.thinking and self.schemas:
            flushed = self.flush()
            self.body = []
            return flushed
        text = self.stream.step(self.tok, token)
        return self._emit_text(text)
