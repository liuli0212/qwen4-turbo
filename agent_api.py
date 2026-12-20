"""Loopback-only Qwen4 chat completions for Hermes. All inference is local."""

from runtime import Worker, Job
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
from functools import lru_cache
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen4-35B-A3B-oQ6e-mtp"
DIR = Path(os.getenv("Q4_MODEL_DIR") or (Path.home() / ".omlx/models/mlx-community" / MODEL)).expanduser()
LIMIT = 524288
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


def image_bundle(messages):
    """Only decode inline image data. Never follow a URL or open a client path."""
    import numpy as np
    from PIL import Image, ImageOps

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
            try:
                with Image.open(
                    io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]
                ) as image:
                    if image.width * image.height > 25000000 or max(
                        image.size
                    ) > 100 * min(image.size):
                        raise ValueError("Unsupported dimensions")
                    image = ImageOps.exif_transpose(image).convert("RGB")
            except (Image.DecompressionBombError, OSError) as e:
                raise ValueError("Invalid image") from e
            # 2x2 spatial merge, one repeated temporal pair per still.
            w, h = image.size
            scale = math.sqrt(min(1048576, max(65536, w * h)) / (w * h))
            gw, gh = [2 * max(1, round(d * scale / 32)) for d in (w, h)]
            pixels += gw * gh
            if pixels > 8192 or max(gw, gh) > 512:
                raise ValueError("Image patch budget exceeded")
            px = (
                np.asarray(
                    image.resize((gw * 16, gh * 16), Image.Resampling.BICUBIC),
                    dtype=np.float32,
                )
                / 127.5
                - 1
            )
            tiles = px.reshape(gh // 2, 2, 16, gw // 2, 2, 16, 3).transpose(
                0, 3, 1, 4, 2, 5, 6
            )
            patches = np.repeat(tiles.reshape(-1, 1, 16, 16, 3), 2, axis=1).astype(
                "<f4", copy=False
            )
            key = int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") or 1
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
    if not match or match[1].strip() not in schemas:
        raise ValueError("Unknown tool")
    name = match[1].strip()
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
            raise ValueError("Malformed parameter")
        key, val = param.group(1).strip(), param.group(2)
        if key in args or (
            key not in props and schema.get("additionalProperties") is False
        ):
            raise ValueError("Invalid parameter")
        args[key] = _coerce_param(val, props.get(key, {}))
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
            raise ValueError("Invalid parameter type")
        if "enum" in spec and v not in spec["enum"]:
            raise ValueError("Invalid enum")
    if not set(schema.get("required", [])).issubset(args):
        raise ValueError("Missing argument")
    # Validate nested arrays, objects, numeric bounds and union alternatives.
    # An empty registry prevents network lookup of external schema references.
    try:
        Draft202012Validator(schema, registry=Registry()).validate(args)
    except Exception as exc:
        raise ValueError("Arguments violate function schema") from exc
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


def repair_input(messages):
    # Preserve the original dialogue and its cached prefix on a retry.
    repair = dict(
        role="system",
        content=(
            "Return one valid native XML function call, no prose. Use only the listed functions. "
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
            except (ValueError, TypeError, OverflowError):
                self.invalid = True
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
            background = policy.priority == "background"
            if background and not worker.background.acquire(blocking=False):
                return self.error(503, "Background queue full")
            try:
                if not worker.admit.acquire(blocking=False):
                    return self.error(503, "Local GPU busy")
                try:
                    self.chat(req, policy)
                finally:
                    worker.admit.release()
            finally:
                if background:
                    worker.background.release()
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
        choice = req.get("tool_choice") or "auto"
        raw_tools = req.get("tools") or []
        if choice == "none":
            tools = []
        elif choice in ("auto", "required"):
            tools = raw_tools
        elif isinstance(choice, dict) and choice.get("type") == "function":
            fname = (choice.get("function") or {}).get("name")
            tools = [
                t for t in raw_tools if (t.get("function") or {}).get("name") == fname
            ]
            if not tools:
                return self.error(400, f"Unknown tool_choice function: {fname}")
        else:
            return self.error(400, "Unsupported tool_choice")
        effort = policy.effort
        schemas = {t["function"]["name"]: t["function"] for t in tools}
        if len(schemas) != len(tools) or any(
            not isinstance(k, str) or not k for k in schemas
        ):
            return self.error(400, "Supply unique named functions")
        for spec in schemas.values():
            params = spec.get("parameters")
            if params is not None:
                if not isinstance(params, dict):
                    return self.error(400, "Invalid tool parameter schema")
                try:
                    check_tool_schema(params)
                except SchemaError:
                    return self.error(400, "Invalid tool parameter JSON Schema")
        stops = req.get("stop")
        if isinstance(stops, str):
            stops = [stops]
        elif stops is not None and not isinstance(stops, list):
            return self.error(400, "Invalid stop parameter")
        raw_temp = req.get("temperature")
        raw_top_p = req.get("top_p")
        raw_top_k = req.get("top_k")
        raw_seed = req.get("seed")
        if any(isinstance(v, bool) for v in (raw_temp, raw_top_p, raw_top_k, raw_seed)):
            return self.error(400, "Invalid sampling or stop options")
        temp = 0.0 if raw_temp is None else float(raw_temp)
        top_p = 1.0 if raw_top_p is None else float(raw_top_p)
        top_k = 0 if raw_top_k is None else int(raw_top_k)
        if raw_seed is None:
            seed = None
        elif isinstance(raw_seed, int):
            seed = raw_seed
        else:
            return self.error(400, "Invalid sampling or stop options")
        if (
            not math.isfinite(temp)
            or not math.isfinite(top_p)
            or not 0 <= temp <= 2
            or not 0 < top_p <= 1
            or not 0 <= top_k <= 248320
            or (seed is not None and not 0 <= seed < 2**64)
            or (
                stops
                and (
                    len(stops) > 16
                    or any(
                        not isinstance(v, str) or not 0 < len(v) <= 1024 for v in stops
                    )
                )
            )
        ):
            return self.error(400, "Invalid sampling or stop options")
        messages = req["messages"]
        if choice == "required" or isinstance(choice, dict):
            if not tools:
                return self.error(400, "A tool is required but none were supplied")
            messages = [
                *messages,
                dict(
                    role="system",
                    content="Call a listed function for this request. Use the native XML tool format.",
                ),
            ]
        if len(tools) > 512 or not isinstance(messages, list):
            return self.error(400, "Invalid tool count or message list")
        with worker.encoding:
            ids = worker.encoder.encode(messages, tools, effort)
            # The model places the effort instruction BEFORE the tools. For
            # long adaptive chats keep the same high header on every turn.
            # Close the native thinking block at the tail for direct answers.
            stable = (self.trace.row["requested_effort"] == "auto" and len(ids) >= 16384 and
                      policy.task in ("chat", "review") and not images)
            if stable and effort != "high":
                ids = worker.encoder.encode(messages, tools, "high")
                if effort == "off":
                    ids.append(248069)
                    if len(ids) >= LIMIT:
                        raise ContextOverflow()
                else:
                    effort = "high"
            self.trace.row["template_effort"] = "high" if stable else effort
        if images:
            expanded = []
            it = iter(images)
            for tok in ids:
                if tok == 248056:
                    _, gh, gw, _ = next(it)
                    expanded.extend([tok] * (gh * gw // 4))
                else:
                    expanded.append(tok)
            if len(expanded) >= LIMIT:
                raise ContextOverflow()
            if next(it, None) is not None:
                return self.error(400, "Invalid image placement")
            ids = expanded
        print(
            f"request prompt={len(ids)} tools={len(tools)} effort={effort} stream={bool(req.get('stream'))} temp={temp}",
            flush=True,
        )
        limit = req.get("max_completion_tokens")
        if limit is None:
            limit = req.get("max_tokens")
        if isinstance(limit, bool):
            return self.error(400, "Invalid output limit")
        n = (
            default_max_tokens(len(ids), tools, policy.task)
            if limit is None
            else int(limit)
        )
        if n < 1:
            return self.error(400, "Invalid output limit")
        n = min(n, LIMIT - len(ids))
        streaming = bool(req.get("stream"))
        self.trace.row.update(
            context_tokens=len(ids),
            tools=len(tools),
            images=len(images),
            effort=effort,
            stream=streaming,
            temperature=temp,
            max_tokens=n,
            prepare_ms=self.trace.elapsed(),
        )
        meta = dict(
            id=self.trace.row["id"],
            model=MODEL,
            created=int(time.time()),
            object="chat.completion.chunk" if streaming else "chat.completion",
        )

        def chunk(delta, finish=None):
            self.sse(
                dict(**meta, choices=[dict(index=0, delta=delta, finish_reason=finish)])
            )

        required = choice == "required" or isinstance(choice, dict)
        if streaming:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.started = True
            chunk({"role": "assistant"})
        count = 0
        prompt_count = 0
        cached = 0
        msg = {"role": "assistant", "content": ""}
        anchor = tool_boundary(ids, required) if tools and not images else 0
        for attempt in range(2):
            decoder = Decoder(worker.encoder.tok, schemas, effort != "off", stops=stops)
            job = Job(ids, n, bool(images), temp)
            job.anchor = anchor
            job.priority = policy.priority
            job.transient = policy.transient
            job.task = policy.task
            job.trace = self.trace
            self.trace.jobs.append(job)
            gen = worker.generate(
                job,
                ids,
                n,
                self.pulse,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                images=images,
            )
            last_tok = None
            visible = False

            def emit(delta):
                nonlocal visible
                if not delta:
                    return
                if required and "content" in delta:
                    return
                visible = True
                if streaming:
                    chunk(delta)
                    if delta.get("reasoning_content"):
                        self.trace.reasoning()
                    if delta.get("content"):
                        self.trace.visible()
                else:
                    for k, v in delta.items():
                        msg[k] = msg.get(k, "") + v

            try:
                for token in gen:
                    last_tok = token
                    count += 1
                    emit(decoder.push(token))
                    if decoder.stopped:
                        worker.drain(job, gen, stopped=True)
                        break
            except BaseException:
                try:
                    worker.drain(job, gen)
                except Exception:
                    pass
                raise
            prompt_count += len(ids)
            cached += job.cached or 0
            emit(decoder.flush())
            finish = "stop" if last_tok in END or decoder.stopped else "length"
            bad = (
                decoder.invalid
                or decoder.body is not None
                or (required and not decoder.calls)
            )
            if not bad:
                break
            with worker.queue.cv:
                worker.invalid_calls += 1
            # Never execute a partial or malformed group. Retry once only if
            # nothing has been exposed to the caller and budget remains.
            if (
                not attempt
                and not visible
                and not images
                and finish != "length"
                and n > count
            ):
                with worker.encoding:
                    ids = worker.encoder.encode(repair_input(messages), tools,
                                                "high" if stable else effort)
                    if stable and effort == "off":
                        ids.append(248069)
                n = min(n - count, LIMIT - len(ids))
                if n > 0:
                    continue
            if finish == "length" and not decoder.invalid:
                if decoder.calls and decoder.body is None:
                    break
                if not required:
                    decoder.calls = []
                    break
            return self.error(
                422, "Model did not emit a valid tool call. No action was dispatched."
            )
        if decoder.calls:
            if req.get("parallel_tool_calls") is False:
                decoder.calls = decoder.calls[:1]
            finish = "tool_calls"
            self.trace.row["tool_calls"] = len(decoder.calls)
            if streaming:
                chunk(
                    {
                        "tool_calls": [
                            dict(**c, index=i) for i, c in enumerate(decoder.calls)
                        ]
                    }
                )
                self.trace.visible()
            else:
                msg["tool_calls"] = decoder.calls
                msg["content"] = msg["content"] or None
        usage = dict(
            prompt_tokens=prompt_count,
            completion_tokens=count,
            total_tokens=prompt_count + count,
            prompt_tokens_details=dict(cached_tokens=cached),
        )
        if len(self.trace.jobs) > 1:
            # Aggregate compute remains visible for accounting. Hermes uses
            # these first-attempt fields for its window and compression meter.
            first = self.trace.jobs[0]
            usage.update(initial_prompt_tokens=first.length,
                         initial_cached_tokens=first.cached or 0)
        if streaming:
            chunk({}, finish)
            if (req.get("stream_options") or {}).get("include_usage"):
                self.sse(dict(**meta, choices=[], usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_json(
                200,
                dict(
                    **meta,
                    choices=[dict(index=0, message=msg, finish_reason=finish)],
                    usage=usage,
                ),
            )
        self.trace.row.update(status=200, finish_reason=finish)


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
