"""Loopback-only Qwen4 chat completions for Hermes. All inference is local."""

from runtime import LIMIT, MAX_VISION_PATCHES, Worker, Job, decode_image_u8
from request_policy import policy_for
from inference_log import Trace
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
import io
import math
import base64
import hashlib
import hmac
import importlib.util
import json
import os
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from collections import OrderedDict
from contextlib import ExitStack, suppress
from functools import lru_cache
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen4-35B-A3B-oQ6e-mtp"
DIR = Path(os.getenv("Q4_MODEL_DIR") or (Path.home() / ".omlx/models/mlx-community" / MODEL)).expanduser()
TITLE_MAX_TOKENS = 256
DEFAULT_MAX_TOKENS = max(1, int(os.getenv("Q4_DEFAULT_MAX_TOKENS", "32768")))
END = (248044, 248046)
PORT = int(os.getenv("Q4_PORT", "8317"))
KEY = Path(os.getenv("Q4_API_KEY_FILE") or (Path.home() / ".hermes/qwen-turbo.key")).expanduser()


def default_max_tokens(prompt_len, tools, task):
    # Reserve the requested output first. Slot selection must follow the
    # budget, even for short prompts that may trigger long reasoning.
    if task == "title":
        return min(DEFAULT_MAX_TOKENS, TITLE_MAX_TOKENS)
    return DEFAULT_MAX_TOKENS


def has_vision(messages):
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in (
                    "image_url",
                    "input_image",
                ):
                    return True
    return False


_IMAGE_META_LOCK = threading.Lock()
_IMAGE_META_CACHE = OrderedDict()  # sha256_bytes -> (key_u64, gh, gw)
_IMAGE_META_MAX = 256


def image_bundle(messages):
    """Only decode inline image data. Never follow a URL or open a client path.

    Metadata for previously seen images is cached by full SHA256 (metadata only,
    never raw pixels) so historical turns skip PIL decode/resize and send 0-byte
    metadata headers unless the worker requests materialization via MISSING_IMAGE_DATA.
    """
    images = []
    pixels = 0
    for m in messages:
        if not isinstance(m.get("content"), list):
            continue
        for part in m["content"]:
            if not isinstance(part, dict) or part.get("type") not in (
                "image_url",
                "input_image",
            ):
                continue
            u = part.get("image_url") or part.get("url")
            url = u.get("url") if isinstance(u, dict) else u
            if (
                len(images) >= 8
                or not isinstance(url, str)
                or not url.startswith("data:image/")
            ):
                raise ValueError("Expected up to eight inline images")
            header, body = url.split(",", 1)
            if not header.endswith(";base64"):
                raise ValueError("Expected inline base64")
            raw = base64.b64decode(body, validate=True)
            digest = hashlib.sha256(raw).digest()
            with _IMAGE_META_LOCK:
                meta = _IMAGE_META_CACHE.get(digest)
                if meta is not None:
                    _IMAGE_META_CACHE.move_to_end(digest)
            if meta is not None:
                key, gh, gw = meta
                pixels += gw * gh
                if pixels > MAX_VISION_PATCHES:
                    raise ValueError("Image patch budget exceeded")
                # Keep raw bytes scoped to this request for lazy materialization on miss.
                images.append((key, gh, gw, raw))
            else:
                gh, gw, patches = decode_image_u8(raw)
                pixels += gw * gh
                if pixels > MAX_VISION_PATCHES:
                    raise ValueError("Image patch budget exceeded")
                key = int.from_bytes(digest[:8], "little") or 1
                with _IMAGE_META_LOCK:
                    _IMAGE_META_CACHE[digest] = (key, gh, gw)
                    _IMAGE_META_CACHE.move_to_end(digest)
                    while len(_IMAGE_META_CACHE) > _IMAGE_META_MAX:
                        _IMAGE_META_CACHE.popitem(last=False)
                images.append((key, gh, gw, patches))
            part["type"] = "image_url"
    return images


class ContextOverflow(ValueError):
    pass


def reasoning_level(req):
    settings = req.get("reasoning") or {}
    if isinstance(settings, str):
        settings = {"effort": settings}
    effort = req.get("reasoning_effort") or settings.get("effort") or "off"
    effort = {
        "none": "off",
        "minimal": "low",
        "medium": "auto" if os.getenv("Q4_AUTO_EFFORT", "0") == "1" else "high",
        "max": "xhigh",
        "ultra": "xhigh",
    }.get(effort, effort)
    enabled = (req.get("chat_template_kwargs") or {}).get(
        "enable_thinking", settings.get("enabled")
    )
    if enabled is False or settings.get("type") == "disabled":
        return "off"
    if enabled is True and effort == "off" and not (req.get("reasoning_effort") or settings.get("effort")):
        return "high"
    if effort not in ("off", "low", "high", "xhigh", "auto"):
        raise ValueError("Bad effort")
    return effort


class Encoder:
    def __init__(self):
        # Use the installed model's own segment boundaries. Control tokens
        # inside user text and tool results must remain ordinary text.
        path = DIR / "encoding_qwen4.py"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
        ):
            raise RuntimeError("Qwen4 encoder changed, review before loading")
        spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.chat = mod.Qwen4ChatEncoder(self)
        tok_path = DIR / "tokenizer-compat/tokenizer.json"
        if not tok_path.is_file():
            tok_path = DIR / "tokenizer.json"
        self.tok, self.data = [
            Tokenizer.from_file(str(tok_path))
            for _ in range(2)
        ]
        self.data.encode_special_tokens = True
        self.clear()

    def clear(self):
        self.previous = OrderedDict()
        self.units = 0

    def tokenize_segment(self, text, allow_special):
        key = (text, allow_special)
        ids = self.previous.get(key)
        if ids is not None:
            self.previous.move_to_end(key)
            return ids
        ids = (
            (self.tok if allow_special else self.data)
            .encode(text, add_special_tokens=False)
            .ids
        )
        # Preserve tokenization across short title and tool requests. Bound both
        # text and token storage even for repeated malformed inputs.
        size = len(text) * 4 + len(ids) * 36
        if size <= 48 * 1024 * 1024:
            self.previous[key] = ids
            self.units += size
            while self.units > 64 * 1024 * 1024 or len(self.previous) > 8192:
                (old, _), old_ids = self.previous.popitem(last=False)
                self.units -= len(old) * 4 + len(old_ids) * 36
        return ids

    def encode(self, messages, tools=None, effort="off"):
        for m in messages:
            if isinstance(m.get("content"), list):
                for part in m["content"]:
                    if not isinstance(part, str) and part["type"] not in (
                        "text",
                        "image_url",
                    ):
                        raise ValueError("Text only")
        if tools:
            # Hermes may include examples of its human-readable transcript
            # format. Keep the model on its native tool protocol instead.
            messages = list(messages)
            i = next(
                (
                    i
                    for i, m in enumerate(messages)
                    if m.get("role") not in ("system", "developer")
                ),
                len(messages),
            )
            messages.insert(
                i,
                dict(
                    role="system",
                    content=(
                        "When a tool is needed, use the native XML function and parameter format described in # Tools. "
                        "Emit the tool call directly without a preamble. Never print a transcript or simulate tool results. "
                        "After a tool response, use the returned data to answer the user's request."
                    ),
                ),
            )
        ids = self.chat.render_tokens(
            messages, tools, reasoning_effort=effort, add_generation_prompt=True
        )
        if len(ids) >= LIMIT:
            raise ContextOverflow("Context overflow")
        return ids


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
    match = re.fullmatch(
        r"\s*<function=([^<>\n]+)>\s*(.*?)(?:</function>)?\s*", body, re.S
    )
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
        param = re.match(
            r"\s*<parameter=([^<>\n]+)>\r?\n?(.*?)\r?\n?</parameter>(?=\s*(?:<parameter=|\Z))",
            remaining,
            re.S,
        )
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
        actual = {
            str: "string",
            int: "integer",
            bool: "boolean",
            float: "number",
            dict: "object",
            list: "array",
            type(None): "null",
        }[type(v)]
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


def tool_boundary(ids, required):
    # Retain the common im_start before any ephemeral instructions. With
    # tool_choice=required the next turn omits the forced system message.
    if len(ids) < 128:
        return 0
    markers = (i for i in range(len(ids)-1, -1, -1) if ids[i] == 248045)
    start = next(markers, -1)
    if start < 0 or ids[start+1:start+3] != [74455, 198]:
        return 0
    if required:
        start = next(markers, -1)
        if start < 0 or ids[start+1:start+3] != [8678, 198]:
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
    def __init__(self, tok, schemas, thinking, stops=None):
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
        if token in END:
            return self.flush()
        if self.body is not None:
            if token != 248059:
                self.body.append(token)
                return None
            raw = self.tok.decode(self.body, skip_special_tokens=False)
            self.body = None
            try:
                self.calls.append(parse_call(raw, self.schemas))
            except (ValueError, TypeError, OverflowError) as exc:
                self.invalid = True
                if self.error is None:
                    self.error = str(exc) or type(exc).__name__
                return None
            return None
        if token == 248069:
            self.thinking = False
            return None
        if token == 248068:
            self.thinking = True
            return None
        if token == 248058 and not self.thinking and self.schemas:
            flushed = self.flush()
            self.body = []
            return flushed
        text = self.stream.step(self.tok, token)
        return self._emit_text(text)


class RequestError(ValueError):
    """Validation failure with a message safe to return to the client."""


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


def sampling_options(req):
    stops = req.get("stop")
    if isinstance(stops, str):
        stops = [stops]
    elif stops is not None and not isinstance(stops, list):
        raise RequestError("Invalid stop parameter")

    invalid = "Invalid sampling or stop options"
    if stops and (len(stops) > 16 or any(
        not isinstance(v, str) or not 0 < len(v) <= 1024 for v in stops
    )):
        raise RequestError(invalid)

    temp, top_p, top_k, seed = (req.get(k) for k in ("temperature", "top_p", "top_k", "seed"))
    if any(isinstance(v, bool) for v in (temp, top_p, top_k, seed)):
        raise RequestError(invalid)
    temp = 0.0 if temp is None else float(temp)
    top_p = 1.0 if top_p is None else float(top_p)
    top_k = 0 if top_k is None else int(top_k)
    if not (0 <= temp <= 2 and 0 < top_p <= 1 and 0 <= top_k <= 248320):
        raise RequestError(invalid)
    if seed is not None and (not isinstance(seed, int) or not 0 <= seed < 2**64):
        raise RequestError(invalid)
    return dict(temp=temp, top_p=top_p, top_k=top_k, seed=seed), stops


def output_budget(req, length, tools, task):
    limit = req.get("max_completion_tokens")
    if limit is None:
        limit = req.get("max_tokens")
    if isinstance(limit, bool):
        raise RequestError("Invalid output limit")
    n = default_max_tokens(length, tools, task) if limit is None else int(limit)
    if n < 1:
        raise RequestError("Invalid output limit")
    return min(n, LIMIT - length)


def expand_images(ids, images):
    expanded = []
    remaining = iter(images)
    for token in ids:
        if token == 248056:
            _, height, width, _ = next(remaining)
            expanded.extend([token] * (height * width // 4))
        else:
            expanded.append(token)
    if len(expanded) >= LIMIT:
        raise ContextOverflow()
    if next(remaining, None) is not None:
        raise RequestError("Invalid image placement")
    return expanded


def encode_prompt(messages, tools, images, policy, requested_effort):
    effort = policy.effort
    image_extra = sum((gh // 2) * (gw // 2) - 1 for _, gh, gw, _ in images)
    with worker.encoding:
        ids = worker.encoder.encode(messages, tools, effort)
        # Keep the header stable across long adaptive turns (text and multimodal).
        # For a direct answer, close the thinking block at the end of the prompt.
        effective_len = len(ids) + image_extra
        stable = (requested_effort == "auto" and effective_len >= 16384
                  and policy.task in ("chat", "review"))
        template = "high" if stable else effort
        if template != effort:
            ids = worker.encoder.encode(messages, tools, template)
            if effort == "off":
                ids.append(248069)
                if len(ids) + image_extra >= LIMIT:
                    raise ContextOverflow()
            else:
                effort = template
    if images:
        ids = expand_images(ids, images)
    return ids, effort, template


class ChatResponse:
    """One reply, including any tool repair, sent as JSON or streamed as SSE."""

    def __init__(self, handler, req, required):
        self.handler = handler
        self.trace = handler.trace
        self.req = req
        self.required = required
        self.streaming = bool(req.get("stream"))
        self.message = {"role": "assistant", "content": ""}
        self.count = 0
        self.visible = False
        self.meta = dict(
            id=self.trace.row["id"], model=MODEL, created=int(time.time()),
            object="chat.completion.chunk" if self.streaming else "chat.completion",
        )

    def start(self):
        if self.streaming:
            self.handler.send_response(200)
            self.handler.send_header("Content-Type", "text/event-stream")
            self.handler.send_header("Cache-Control", "no-cache")
            self.handler.end_headers()
            self.handler.started = True
            self.chunk({"role": "assistant"})

    def chunk(self, delta, finish=None):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        self.handler.sse(dict(**self.meta, choices=[choice]))

    def emit(self, delta):
        if not delta or (self.required and "content" in delta):
            return
        if delta.get("content"):
            self.visible = True
        if self.streaming:
            self.chunk(delta)
            if delta.get("reasoning_content"):
                self.trace.reasoning()
            if delta.get("content"):
                self.trace.visible()
        else:
            for key, text in delta.items():
                self.message[key] = self.message.get(key, "") + text

    def consume(self, job, gen, decoder):
        last_token = None
        try:
            for last_token in gen:
                self.count += 1
                self.emit(decoder.push(last_token))
                if decoder.stopped:
                    worker.drain(job, gen, stopped=True)
                    break
        except BaseException:
            # Drain the native frame before another request takes the stream.
            with suppress(Exception):
                worker.drain(job, gen)
            raise
        self.emit(decoder.flush())
        return "stop" if last_token in END or decoder.stopped else "length"

    def usage(self):
        jobs = self.trace.jobs
        prompt = sum(job.length for job in jobs)
        usage = dict(
            prompt_tokens=prompt,
            completion_tokens=self.count,
            total_tokens=prompt + self.count,
            prompt_tokens_details=dict(cached_tokens=sum(job.cached or 0 for job in jobs)),
        )
        if len(jobs) > 1:
            # Hermes uses the initial request alone for its context meter.
            usage.update(initial_prompt_tokens=jobs[0].length, initial_cached_tokens=jobs[0].cached or 0)
        return usage

    def finish(self, reason, calls):
        if calls:
            if self.req.get("parallel_tool_calls") is False:
                calls = calls[:1]
            reason = "tool_calls"
            self.trace.row["tool_calls"] = len(calls)
            if self.streaming:
                self.chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
                self.trace.visible()
            else:
                self.message["tool_calls"] = calls
                self.message["content"] = self.message["content"] or None
        if self.streaming:
            self.chunk({}, reason)
            if (self.req.get("stream_options") or {}).get("include_usage"):
                self.handler.sse(dict(**self.meta, choices=[], usage=self.usage()))
            self.handler.wfile.write(b"data: [DONE]\n\n")
        else:
            choice = dict(index=0, message=self.message, finish_reason=reason)
            self.handler.send_json(200, dict(**self.meta, choices=[choice], usage=self.usage()))
        self.trace.row.update(status=200, finish_reason=reason)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(600)
        self.started = False

    def log_message(self, *args):
        pass

    def send_json(self, status, data):
        buf = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def error(self, status, msg, code=None):
        if getattr(self, "trace", None):
            self.trace.row.update(status=status, finish_reason="error")
        payload = dict(
            error=dict(
                message=msg,
                type="invalid_request_error" if status < 500 else "server_error",
            )
        )
        if code:
            payload["error"]["code"] = code
        if self.started:
            self.sse(payload)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_json(status, payload)

    def auth(self):
        if not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.bearer
        ):
            self.error(401, "Invalid API key")
            return False
        return True

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, dict(status="ok", loaded=worker.info(details=False)["loaded"]))
        elif self.auth():
            if self.path.rstrip("/") == "/v1/metrics":
                self.send_json(200, worker.info())
            elif self.path.rstrip("/") == "/v1/models":
                self.send_json(
                    200,
                    dict(
                        object="list",
                        data=[
                            dict(
                                id=MODEL,
                                object="model",
                                owned_by="local",
                                context_length=LIMIT,
                                max_model_len=LIMIT,
                            )
                        ],
                    ),
                )
            else:
                self.error(404, "Unknown endpoint")

    def sse(self, event):
        self.wfile.write(
            ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()
        )

    def pulse(self):
        if self.started:
            self.wfile.write(b": working\n\n")
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(
            1, socket.MSG_PEEK
        ):
            raise ConnectionResetError()

    def do_POST(self):
        if not self.auth():
            return
        if self.path == "/v1/cache/pack" and not worker.cold_int8:
            return self.error(409, "Cold INT8 is not enabled")
        if self.path in (
            "/v1/cache/pack",
            "/v1/cache/trim",
            "/v1/cache/flush",
            "/v1/cache/save",
            "/v1/cache/unload",
        ):
            if not worker.maintenance(self.path.split("/")[-1].upper()):
                return self.error(409, "GPU busy or maintenance failed")
            return self.send_json(200, worker.info())
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self.error(404, "Use /v1/chat/completions")
        self.trace = Trace(MODEL)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 32 * 1024 * 1024:
                return self.error(413, "Invalid body size")
            req = json.loads(self.rfile.read(size))
            if not isinstance(req, dict) or req.get("model") != MODEL:
                return self.error(404, "Unknown model")
            n_choices = req.get("n", 1)
            if (
                not req.get("messages")
                or isinstance(n_choices, bool)
                or n_choices != 1
            ):
                return self.error(400, "Require messages and n=1")
            if not isinstance(req["messages"], list):
                return self.error(400, "Invalid messages")
            tools = [] if req.get("tool_choice") == "none" else req.get("tools", [])
            # oMLX compatibility: disable writes only. Native per-request
            # controls take precedence and cannot enable a disabled store.
            if self.headers.get("X-oMLX-Cache-Store", "").strip().lower() == "off":
                req.setdefault("q4_persist", False)
            requested = reasoning_level(req)
            self.trace.row["requested_effort"] = requested
            policy = policy_for(req, tools, requested)
            self.trace.row.update(priority=policy.priority, task=policy.task,
                                  transient=policy.transient)
            # Leave two admission slots for interactive traffic under load.
            with ExitStack() as admission:
                if policy.priority == "background":
                    if not worker.background.acquire(blocking=False):
                        return self.error(503, "Background queue full")
                    admission.callback(worker.background.release)
                if not worker.admit.acquire(blocking=False):
                    return self.error(503, "Local GPU busy")
                admission.callback(worker.admit.release)
                self.chat(req, policy)
        except RequestError as exc:
            self.error(400, str(exc))
        except ContextOverflow:
            self.error(400, f"Maximum context length is {LIMIT} tokens including output.",
                       "context_length_exceeded")
        except (
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
            KeyError,
            IndexError,
            RecursionError,
            StopIteration,
        ):
            self.error(
                400,
                "Invalid messages, tools or generation parameters.",
            )
        except (ConnectionError, socket.timeout):
            if self.trace.row["status"] == 500:
                self.trace.row.update(status=499, finish_reason="cancelled")
        except Exception as exc:
            print("worker error:", type(exc).__name__, file=sys.stderr)
            self.error(500, "Local inference failed")
        finally:
            self.trace.finish()
            self.trace = None

    def chat(self, req, policy):
        fmt = req.get("response_format")
        if fmt is not None and fmt != {"type": "text"}:
            # Hermes recognizes this exact rejection and retries without the
            # constraint. Reject before opening SSE or consuming any GPU time.
            return self.error(400, "response_format unavailable except for text",
                              "unsupported_parameter")
        try:
            images = (
                image_bundle(req["messages"]) if has_vision(req["messages"]) else []
            )
        except (ValueError, TypeError):
            return self.error(
                400, "Use inline base64 PNG, JPEG or WebP within the image limits"
            )
        tools, schemas, required = request_tools(req)
        sampling, stops = sampling_options(req)
        messages = req["messages"]
        if required:
            messages = [*messages, dict(
                role="system",
                content="Call a listed function for this request. Use the native XML tool format.",
            )]
        if len(tools) > 512:
            return self.error(400, "Invalid tool count or message list")

        ids, effort, template = encode_prompt(
            messages, tools, images, policy, self.trace.row["requested_effort"]
        )
        budget = output_budget(req, len(ids), tools, policy.task)
        temp = sampling["temp"]
        response = ChatResponse(self, req, required)
        print(
            f"request prompt={len(ids)} tools={len(tools)} effort={effort} stream={response.streaming} temp={temp}",
            flush=True,
        )
        self.trace.row.update(
            context_tokens=len(ids), tools=len(tools), images=len(images),
            effort=effort, template_effort=template, stream=response.streaming,
            temperature=temp, max_tokens=budget, prepare_ms=self.trace.elapsed(),
        )
        anchor = tool_boundary(ids, required) if tools and not images else 0
        response.start()
        for attempt in range(2):
            decoder = Decoder(worker.encoder.tok, schemas, effort != "off", stops=stops)
            job = Job(ids, budget, bool(images), temp)
            job.anchor = anchor
            job.priority = policy.priority
            job.transient = policy.transient
            job.task = policy.task
            job.trace = self.trace
            self.trace.jobs.append(job)
            gen = worker.generate(job, ids, budget, self.pulse, images=images, **sampling)
            reason = response.consume(job, gen, decoder)

            complete = not decoder.invalid and decoder.body is None
            if complete and (decoder.calls or not required):
                return response.finish(reason, decoder.calls)

            with worker.queue.cv:
                worker.invalid_calls += 1
            reason_msg = decoder.error or (
                "Unclosed tool call" if decoder.body is not None else "No tool call emitted"
            )
            print(
                f"invalid_tool_call attempt={attempt + 1} reason={reason_msg!r} "
                f"images={len(images)} visible={response.visible}",
                flush=True,
            )
            # A truncated optional call may end as plain text. Never expose
            # a partial group, or start a retry after sending visible text.
            if reason == "length" and not decoder.invalid and not required:
                return response.finish(reason, [])
            if attempt or response.visible or reason == "length" or budget <= response.count:
                break

            try:
                with worker.encoding:
                    ids = worker.encoder.encode(repair_input(messages, reason_msg), tools, template)
                    if template == "high" and effort == "off":
                        ids.append(248069)
                if images:
                    ids = expand_images(ids, images)
            except ContextOverflow:
                break
            if not response.streaming:
                response.message.pop("reasoning_content", None)
            budget = min(budget - response.count, LIMIT - len(ids))
            if budget <= 0:
                break
        return self.error(422, "Model did not emit a valid tool call. No action was dispatched.")


if __name__ == "__main__":
    worker = Worker(Encoder())

    class Server(ThreadingHTTPServer):
        request_queue_size = 32

    with Server(("127.0.0.1", PORT), Handler) as server:
        key = KEY.read_text().strip()
        if len(key) < 32:
            raise ValueError("Missing local key")
        server.bearer = ("Bearer " + key).encode()
        threading.Thread(target=worker.unload_idle, daemon=True).start()
        threading.Thread(target=worker.monitor.poll, daemon=True).start()
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(
            target=server.shutdown, daemon=True).start())
        try:
            server.serve_forever()
        finally:
            if not worker.maintenance("UNLOAD"):
                worker.stop()
