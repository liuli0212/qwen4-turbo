"""Qwen4 chat template encoding, segment cache, and image pad expansion."""

from collections import OrderedDict
import hashlib
import importlib.util
import sys

from tokenizers import Tokenizer

from config import LIMIT, MODEL_DIR
from tokens import IMAGE_PAD_TOKEN_ID, THINK_CLOSE_ID
from tool_calls import RequestError, repair_input

_ENCODER_SCRIPT_SHA256 = (
    "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
)


class ContextOverflow(ValueError):
    pass


class Encoder:
    def __init__(self, model_dir=MODEL_DIR):
        # Use the installed model's own segment boundaries. Control tokens
        # inside user text and tool results must remain ordinary text.
        path = model_dir / "encoding_qwen4.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != _ENCODER_SCRIPT_SHA256:
            raise RuntimeError("Qwen4 encoder changed, review before loading")
        spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.chat = mod.Qwen4ChatEncoder(self)
        tok_path = model_dir / "tokenizer-compat/tokenizer.json"
        if not tok_path.is_file():
            tok_path = model_dir / "tokenizer.json"
        self.tok, self.data = [Tokenizer.from_file(str(tok_path)) for _ in range(2)]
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

    def encode(self, messages, tools=None, effort="off", *, limit=LIMIT):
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
        if len(ids) >= limit:
            raise ContextOverflow("Context overflow")
        return ids


def expand_images(ids, images, *, limit=LIMIT):
    expanded = []
    remaining = iter(images)
    for token in ids:
        if token == IMAGE_PAD_TOKEN_ID:
            _, height, width, _ = next(remaining)
            expanded.extend([token] * (height * width // 4))
        else:
            expanded.append(token)
    if len(expanded) >= limit:
        raise ContextOverflow()
    if next(remaining, None) is not None:
        raise RequestError("Invalid image placement")
    return expanded


def encode_prompt(
    encoder, lock, messages, tools, images, policy, requested_effort, *, limit=LIMIT
):
    effort = policy.effort
    image_extra = sum((gh // 2) * (gw // 2) - 1 for _, gh, gw, _ in images)
    with lock:
        ids = encoder.encode(messages, tools, effort, limit=limit)
        # Keep the header stable across long adaptive turns (text and multimodal).
        # For a direct answer, close the thinking block at the end of the prompt.
        effective_len = len(ids) + image_extra
        stable = (
            requested_effort == "auto"
            and effective_len >= 16384
            and policy.task in ("chat", "review")
        )
        template = "high" if stable else effort
        if template != effort:
            ids = encoder.encode(messages, tools, template, limit=limit)
            if effort == "off":
                ids.append(THINK_CLOSE_ID)
                if len(ids) + image_extra >= limit:
                    raise ContextOverflow()
            else:
                effort = template
    if images:
        ids = expand_images(ids, images, limit=limit)
    return ids, effort, template


def encode_retry_prompt(
    encoder, lock, messages, tools, images, effort, template, reason_msg, *, limit=LIMIT
):
    image_extra = sum((gh // 2) * (gw // 2) - 1 for _, gh, gw, _ in images)
    with lock:
        ids = encoder.encode(
            repair_input(messages, reason_msg), tools, template, limit=limit
        )
        if template == "high" and effort == "off":
            ids.append(THINK_CLOSE_ID)
        if len(ids) + image_extra >= limit:
            raise ContextOverflow()
    if images:
        ids = expand_images(ids, images, limit=limit)
    return ids
