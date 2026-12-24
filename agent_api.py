"""Loopback-only Qwen4 chat completions for Hermes. All inference is local."""

import argparse
from contextlib import ExitStack, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
import select
import signal
import socket
import sys
import threading
import time

from chat_encoder import (
    ContextOverflow,
    Encoder,
    encode_prompt as _encode_prompt_impl,
    encode_retry_prompt,
    expand_images as _expand_images_impl,
)
from config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SAMPLING,
    KEY_FILE as KEY,
    LIMIT,
    MODEL,
    MODEL_DIR as DIR,
    PORT,
    TITLE_MAX_TOKENS,
)
from inference_log import Trace
from request_policy import policy_for
from runtime import AgentRequestError, Job, Worker
from tokens import END_TOKENS as END, THINK_CLOSE_ID
from tool_calls import (
    Decoder,
    Draft202012Validator,
    RequestError,
    SchemaError,
    check_tool_schema,
    parse_call,
    repair_input,
    request_tools,
    tool_boundary,
)
from vision import (
    IMAGE_META_CACHE as _IMAGE_META_CACHE,
    IMAGE_META_LOCK as _IMAGE_META_LOCK,
    has_vision,
    image_bundle,
)


INVALID_INPUT_ERRORS = (
    AttributeError, TypeError, ValueError, OverflowError, KeyError, IndexError,
    RecursionError, StopIteration,
)


def default_max_tokens(prompt_len, tools, task):
    # A short prompt can still need a long answer. Only titles use a smaller default.
    if task == "title":
        return min(DEFAULT_MAX_TOKENS, TITLE_MAX_TOKENS)
    return DEFAULT_MAX_TOKENS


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

    try:
        return DEFAULT_SAMPLING.for_request(req), stops
    except ValueError as exc:
        raise RequestError(str(exc)) from exc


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
    return _expand_images_impl(ids, images, limit=LIMIT)


def encode_prompt(messages, tools, images, policy, requested_effort, *, owner=None):
    target = owner if owner is not None else globals().get("worker")
    return _encode_prompt_impl(
        target.encoder,
        target.encoding,
        messages,
        tools,
        images,
        policy,
        requested_effort,
        limit=LIMIT,
    )


class ChatResponse:
    """One reply, including any tool repair, sent as JSON or streamed as SSE."""

    __slots__ = (
        "handler",
        "trace",
        "req",
        "required",
        "streaming",
        "worker",
        "message",
        "_parts",
        "count",
        "visible",
        "meta",
    )

    def __init__(self, handler, req, required, target_worker=None):
        self.handler = handler
        self.trace = handler.trace
        self.req = req
        self.required = required
        self.streaming = bool(req.get("stream"))
        self.worker = target_worker if target_worker is not None else globals().get("worker")
        self.message = {"role": "assistant", "content": ""}
        self._parts = {}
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
                chunks = self._parts.get(key)
                if chunks is None:
                    self._parts[key] = [text]
                else:
                    chunks.append(text)

    def reset_reasoning(self):
        self._parts.pop("reasoning_content", None)
        self.message.pop("reasoning_content", None)

    def consume(self, job, gen, decoder):
        last_token = None
        try:
            for last_token in gen:
                self.count += 1
                self.emit(decoder.push(last_token))
                if decoder.stopped:
                    self.worker.drain(job, gen, stopped=True)
                    break
        except BaseException:
            # Drain the native frame before another request takes the stream.
            with suppress(Exception):
                self.worker.drain(job, gen)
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
        if not self.streaming and self._parts:
            for key, chunks in self._parts.items():
                self.message[key] = "".join(chunks)
            self._parts.clear()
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
        self._poller = select.poll()
        self._poller.register(self.connection, select.POLLIN)

    def _worker(self):
        srv = getattr(self, "server", None)
        target = getattr(srv, "worker", None) if srv is not None else None
        return target if target is not None else globals().get("worker")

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
        target = self._worker()
        if self.path == "/health":
            self.send_json(200, dict(status="ok", loaded=target.info(details=False)["loaded"]))
        elif self.auth():
            if self.path.rstrip("/") == "/v1/metrics":
                self.send_json(200, target.info())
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
        poller = getattr(self, "_poller", None)
        if poller is None:
            poller = select.poll()
            poller.register(self.connection, select.POLLIN)
            self._poller = poller
        if poller.poll(0) and not self.connection.recv(1, socket.MSG_PEEK):
            raise ConnectionResetError()

    def do_POST(self):
        if not self.auth():
            return
        target = self._worker()
        if self.path == "/v1/cache/pack" and not target.config.cold_int8:
            return self.error(409, "Cold INT8 is not enabled")
        if self.path in (
            "/v1/cache/pack",
            "/v1/cache/trim",
            "/v1/cache/flush",
            "/v1/cache/save",
            "/v1/cache/unload",
        ):
            if not target.maintenance(self.path.split("/")[-1].upper()):
                return self.error(409, "GPU busy or maintenance failed")
            return self.send_json(200, target.info())
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self.error(404, "Use /v1/chat/completions")
        self.trace = Trace(MODEL)
        try:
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
            except INVALID_INPUT_ERRORS:
                return self.error(400, "Invalid messages, tools or generation parameters.")

            # Leave two admission slots for interactive traffic under load.
            with ExitStack() as admission:
                if policy.priority == "background":
                    if not target.background.acquire(blocking=False):
                        return self.error(503, "Background queue full")
                    admission.callback(target.background.release)
                if not target.admit.acquire(blocking=False):
                    return self.error(503, "Local GPU busy")
                admission.callback(target.admit.release)
                self.chat(req, policy, target)
        except (RequestError, AgentRequestError) as exc:
            self.error(400, str(exc))
        except ContextOverflow:
            self.error(400, f"Maximum context length is {LIMIT} tokens including output.",
                       "context_length_exceeded")
        except (ConnectionError, socket.timeout):
            if self.trace.row["status"] == 500:
                self.trace.row.update(status=499, finish_reason="cancelled")
        except Exception as exc:
            print("worker error:", type(exc).__name__, file=sys.stderr)
            self.error(500, "Local inference failed")
        finally:
            self.trace.finish()
            self.trace = None

    def chat(self, req, policy, target=None):
        target = target if target is not None else self._worker()
        fmt = req.get("response_format")
        if fmt is not None and fmt != {"type": "text"}:
            # Hermes recognizes this exact rejection and retries without the
            # constraint. Reject before opening SSE or consuming any GPU time.
            self.error(400, "response_format unavailable except for text",
                       "unsupported_parameter")
            return None
        try:
            try:
                images = image_bundle(req["messages"])
            except (ValueError, TypeError):
                return self.error(400, "Use inline base64 PNG, JPEG or WebP within the image limits")
            tools, schemas, required = request_tools(req)
            sampling, stops = sampling_options(req)
            messages = req["messages"]
            if required:
                messages = [*messages, dict(
                    role="system",
                    content="Call a listed function for this request. Use the native XML tool format.",
                )]

            ids, effort, template = encode_prompt(
                messages, tools, images, policy, self.trace.row["requested_effort"], owner=target
            )
            budget = output_budget(req, len(ids), tools, policy.task)
        except (RequestError, ContextOverflow):
            raise
        except INVALID_INPUT_ERRORS:
            return self.error(400, "Invalid messages, tools or generation parameters.")

        response = ChatResponse(self, req, required, target)
        print(
            f"request prompt={len(ids)} tools={len(tools)} effort={effort} "
            f"stream={response.streaming} temp={sampling.temperature} top_p={sampling.top_p} top_k={sampling.top_k}",
            flush=True,
        )
        self.trace.row.update(
            context_tokens=len(ids), tools=len(tools), images=len(images),
            effort=effort, template_effort=template, stream=response.streaming,
            **sampling.public_params(),
            max_tokens=budget, prepare_ms=self.trace.elapsed(),
        )
        anchor = tool_boundary(ids, required) if tools and not images else 0
        response.start()
        for attempt in range(2):
            decoder = Decoder(
                target.encoder.tok,
                schemas,
                effort != "off",
                stops=stops,
                call_parser=parse_call,
            )
            job = Job(ids, budget, bool(images), sampling)
            job.anchor = anchor
            job.priority = policy.priority
            job.transient = policy.transient
            job.task = policy.task
            job.trace = self.trace
            self.trace.jobs.append(job)
            gen = target.generate(job, ids, budget, self.pulse, images=images)
            reason = response.consume(job, gen, decoder)

            complete = not decoder.invalid and decoder.body is None
            if complete and (decoder.calls or not required):
                return response.finish(reason, decoder.calls)

            target.record_invalid_call()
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
                ids = encode_retry_prompt(
                    target.encoder,
                    target.encoding,
                    messages,
                    tools,
                    images,
                    effort,
                    template,
                    reason_msg,
                    limit=LIMIT,
                )
            except ContextOverflow:
                break
            if not response.streaming:
                response.reset_reasoning()
            budget = min(budget - response.count, LIMIT - len(ids))
            if budget <= 0:
                break
        return self.error(422, "Model did not emit a valid tool call. No action was dispatched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Qwen4 Turbo OpenAI-compatible server")
    persist_group = parser.add_mutually_exclusive_group()
    persist_group.add_argument(
        "--persist",
        action="store_true",
        default=None,
        help="Enable SSD KV cache persistence (default: off unless Q4_PERSIST=1)",
    )
    persist_group.add_argument(
        "--no-persist",
        action="store_false",
        dest="persist",
        help="Disable SSD KV cache persistence (overrides Q4_PERSIST=1)",
    )
    args = parser.parse_args()
    if args.persist is True:
        os.environ["Q4_PERSIST"] = "1"
    elif args.persist is False:
        os.environ["Q4_PERSIST"] = "0"

    class Server(ThreadingHTTPServer):
        request_queue_size = 32

    with Server(("127.0.0.1", PORT), Handler) as server:
        key = KEY.read_text().strip()
        if len(key) < 32:
            raise ValueError("Missing local key")
        server.bearer = ("Bearer " + key).encode()
        server.worker = Worker(Encoder())
        threading.Thread(target=server.worker.unload_idle, daemon=True).start()
        threading.Thread(target=server.worker.monitor.poll, daemon=True).start()
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(
            target=server.shutdown, daemon=True).start())
        try:
            server.serve_forever()
        finally:
            if not server.worker.maintenance("UNLOAD"):
                server.worker.stop()
