"""OpenAI chat request conversion and presentation outside the native decoding loop."""
from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO
import math
import json
from collections import OrderedDict
import secrets
from threading import Lock
import time

from mistral_common.exceptions import MistralCommonException
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from PIL import Image

from .model_config import MODEL_ID, MODEL_NAME, tokenizer, verbatim
from .parsing import EOS, InvalidOutput, StreamParser, check_tekken
_HISTORY_FIELDS = frozenset((
    "valid_proposals", "source_rounds", "source_displaced", "source_votes",
    "source_accepted", "source_deferred", "source_checked", "source_offmap", "source_offmap_hits",
))
MAX_CONTEXT = 1 << 20
MAX_IMAGES = 8
MAX_PIXELS = 24_000_000
_FIELDS = {
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "reasoning_effort",
    "stream", "stream_options", "max_tokens", "max_completion_tokens", "temperature", "top_p",
    "min_p", "top_k", "seed", "n", "response_format", "stop", "logprobs", "return_token_ids", "user",
}


class BadRequest(ValueError):
    pass


class UnknownModel(BadRequest):
    pass


def _number(value, name: str, high: float, *, positive=False) -> float:
    if (type(value) not in (float, int) or not 0 <= value <= high
            or not math.isfinite(value) or (positive and value == 0)):
        raise BadRequest(f"invalid {name}")
    return float(value)


def _boolean(value, name: str) -> bool:
    if type(value) is not bool:
        raise BadRequest(f"{name} must be a boolean")
    return value


def _check_messages(messages: list[dict]) -> int:
    """Only allow inline image data. Never send a URL or path to image_from_chunk."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a nonempty array")
    count = 0
    pixels = 0
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
            "developer", "system", "user", "assistant", "tool"
        ):
            raise BadRequest("invalid message role")
        content = msg.get("content")
        if isinstance(content, str) or (content is None and msg["role"] == "assistant"):
            continue
        if not isinstance(content, list):
            raise BadRequest("expected text or an array of content parts")
        for part in content:
            if not isinstance(part, dict):
                raise BadRequest("expected a content part")
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                continue
            if part.get("type") != "image_url" or msg["role"] not in ("user", "tool"):
                raise BadRequest("unsupported content part")
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url.startswith((
                "data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"
            )):
                raise BadRequest("use an inline base64 PNG, JPEG or WebP image")
            count += 1
            if count > MAX_IMAGES:
                raise BadRequest("too many images")
            try:
                raw = b64decode(url.split(",", 1)[1], validate=True)
                with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
                    pixels += im.width * im.height
                    if pixels > MAX_PIXELS or getattr(im, "is_animated", False):
                        raise BadRequest("images must be static and within the pixel budget")
                    im.verify()
            except BadRequest:
                raise
            except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as e:
                raise BadRequest("invalid image data") from e
    return count


@dataclass
class Chat:
    model: str
    prompts: list[int]
    params: dict
    tools: tuple[str, ...]
    effort: str
    stream: bool
    include_usage: bool
    return_token_ids: bool


class Service:
    """Tokenization and optional image projection only, with no generation callbacks."""

    def __init__(self, engine, *, vision: str = "cpu", tok=None):
        if vision not in ("cpu", "cuda", "off"):
            raise ValueError("invalid vision mode")
        self.engine = engine
        self.tokenizer = tok if tok is not None else tokenizer()
        check_tekken(self.tokenizer)
        self.vision = vision
        self._tower = None
        self._vision_lock = Lock()
        self._prompt_lock = Lock()
        self._prompts = OrderedDict()
        self.created = int(time.time())

    def prepare(self, spec: dict) -> Chat:
        if not isinstance(spec, dict):
            raise BadRequest("expected a JSON object")
        args = {k: v for k, v in spec.items() if v is not None}
        unknown = sorted(args.keys() - _FIELDS)
        if unknown:
            raise BadRequest("unsupported fields " + ", ".join(unknown))
        model = args.get("model", MODEL_ID)
        if model not in (MODEL_ID, MODEL_NAME, "hyperburst-mistral-5-nano", "hyperburst-mistral5"):
            raise UnknownModel(f"serve requests with model {MODEL_ID}")
        effort = args.get("reasoning_effort", "high")
        if effort not in ("none", "low", "high", "max"):
            raise BadRequest("reasoning_effort must be none, low, high or max")
        if args.get("n", 1) != 1 or type(args.get("n", 1)) is not int:
            raise BadRequest("only one choice per request is supported")
        if args.get("response_format", {"type": "text"}) != {"type": "text"}:
            raise BadRequest("only text response_format is supported")
        if args.get("stop") is not None or args.get("logprobs", False) is not False:
            raise BadRequest("custom stop sequences and logprobs are unsupported")
        if args.get("parallel_tool_calls", True) is not True:
            raise BadRequest("parallel_tool_calls=false requires constrained decoding")
        if args.get("tool_choice", "auto") not in ("auto", "none"):
            raise BadRequest("tool_choice must be auto or none")
        stream = _boolean(args.get("stream", False), "stream")
        opts = args.get("stream_options", {})
        if not isinstance(opts, dict) or set(opts) - {"include_usage"} or (opts and not stream):
            raise BadRequest("invalid stream_options")
        include_usage = _boolean(opts.get("include_usage", False), "include_usage")
        return_ids = _boolean(args.get("return_token_ids", False), "return_token_ids")
        limit = args.get("max_completion_tokens", args.get("max_tokens", 256))
        if (type(limit) is not int or not 0 < limit < MAX_CONTEXT or
                ("max_tokens" in args and (type(args["max_tokens"]) is not int or
                                            limit != args["max_tokens"]))):
            raise BadRequest("invalid or conflicting completion token limits")
        seed = args["seed"] if "seed" in args else secrets.randbits(64)
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise BadRequest("seed must be an unsigned 64-bit integer")
        params = {
            "temperature": _number(args.get("temperature", 1), "temperature", 2),
            "top_p": _number(args.get("top_p", 1), "top_p", 1, positive=True),
            "min_p": _number(args.get("min_p", 0.005), "min_p", 1),
            "max_new_tokens": limit, "seed": seed, "eos_token": EOS,
        }
        if "top_k" in args:
            k = args["top_k"]
            if type(k) is not int or not 0 <= k <= 262144:
                raise BadRequest("top_k must be an integer from 0 through 262144")
            params["top_k"] = k
        tools = args.get("tools", [])
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise BadRequest("tools must be an array of function specifications")
        if args.get("tool_choice") == "none":
            tools = []
        messages = args.get("messages")
        n_images = _check_messages(messages)
        if n_images and self.vision == "off":
            raise BadRequest("image inputs disabled on this server")
        try:
            request = ChatCompletionRequest.from_openai(
                messages=messages, model=MODEL_ID, tools=tools or None, reasoning_effort="low" if effort == "none" else effort)
            names = tuple(t.function.name for t in request.tools or ())
            if len(set(names)) != len(names):
                raise BadRequest("tool names must be unique")
            # Tool schema order affects the tokenizer. Keep the original JSON order.
            key = None
            cached = None
            if not n_images:
                raw = json.dumps([model, messages, tools, effort], ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":"))
                if len(raw) <= 16384:
                    key = raw
                    with self._prompt_lock:
                        cached = self._prompts.get(key)
                        if cached is not None:
                            self._prompts.move_to_end(key)
            if cached is None:
                encoded = self.tokenizer.encode_chat_completion(request)
                if len(encoded.images) != n_images or encoded.audios:
                    raise BadRequest("inconsistent multimodal placeholders")
                cached = tuple(encoded.tokens)
                if key is not None and 0 < len(cached) <= 4096:
                    with self._prompt_lock:
                        self._prompts[key] = cached
                        self._prompts.move_to_end(key)
                        if len(self._prompts) > 128:
                            self._prompts.popitem(last=False)
        except BadRequest:
            raise
        except (MistralCommonException, ValueError, TypeError, AssertionError, AttributeError,
                KeyError, IndexError, OSError, RecursionError) as e:
            # The original exception can include full request payloads and image bytes.
            raise BadRequest("invalid Mistral chat messages or tools") from e
        ids = list(cached)
        # Close an empty reasoning span using the model control tokens.
        if effort == "none":
            ids.extend((34, 35))
        if not ids or len(ids) + limit > MAX_CONTEXT:
            raise BadRequest("prompt and completion exceed the 1,048,576 token limit")
        if n_images:
            with self._vision_lock:
                if self._tower is None:
                    from .vision import Pixtral
                    self._tower = Pixtral(self.vision)
                pos, raw = self._tower.project(ids, encoded.images)
            params.update(image_positions=pos, image_bf16=raw)
        return Chat(model, ids, params, names, effort, stream, include_usage, return_ids)

    def start(self, spec: dict):
        chat = self.prepare(spec)
        budget = getattr(self.engine, "max_context_tokens", MAX_CONTEXT)
        if isinstance(budget, int) and len(chat.prompts) < budget:
            chat.params["max_new_tokens"] = min(chat.params["max_new_tokens"], budget - len(chat.prompts))
        try:
            ticket = self.engine.submit(chat.prompts, **chat.params)
        except ValueError as e:
            raise BadRequest(str(e)) from e
        # The native copy owns the image data throughout prefill.
        chat.params.pop("image_bf16", None)
        return Completion(self.tokenizer, chat, ticket)


class Completion:
    """Only the HTTP client drains native results. A slow client never paces the engine."""

    def __init__(self, tok, chat: Chat, ticket):
        self.tok = tok
        self.chat = chat
        self.ticket = ticket
        self.parser = StreamParser(tok, chat.tools)
        self.meta = {"id": "chatcmpl-" + secrets.token_hex(16), "created": int(time.time()),
                     "model": chat.model}
        self.ids: list[int] = []
        self.received_final = False
        self.counters = {"rounds": 0, "proposed": 0, "accepted": 0}

    def _consume(self, delta):
        if delta is None:
            raise InvalidOutput("generation terminated without a final delta")
        ids = delta.tokens
        self.ids.extend(ids)
        self.received_final = delta.finished
        if delta.finished and (not self.ids or (self.ids[-1] != EOS and
                len(self.ids) != self.chat.params["max_new_tokens"])):
            raise InvalidOutput("inconsistent generation length")
        for k in ("rounds", "proposed", "accepted"):
            self.counters[k] += getattr(delta, k)
        policy = getattr(delta, "history_policy", "off")
        if policy != "off":
            if (policy not in ("vote4", "switch8") or
                    self.counters.get("history_policy", policy if len(ids) == len(self.ids) else "off") != policy):
                raise InvalidOutput("inconsistent history policy")
            self.counters["history_policy"] = policy
            details = delta.history_counts
            if details.keys() != _HISTORY_FIELDS or any(type(v) is not int or v < 0 for v in details.values()):
                raise InvalidOutput("invalid history counters")
            for key, value in details.items():
                self.counters[key] = self.counters.get(key, 0) + value
        elif "history_policy" in self.counters:
            raise InvalidOutput("missing history policy")
        # A verified history edge may recover a token in a four-row round.
        expanded = getattr(delta, "tree16_rounds", 0) or getattr(delta, "linear6_rounds", 0)
        if policy != "off" or getattr(delta, "tree8_rounds", 0) or expanded:
            for k in ("tree8_rounds", "tree_hits", "ngram_hits", "ngram_proposals"):
                self.counters[k] = self.counters.get(k, 0) + getattr(delta, k)
            if expanded or getattr(delta, "draft_stops", 0):
                for k in ("tree16_rounds", "linear6_rounds", "draft_stops"):
                    self.counters[k] = self.counters.get(k, 0) + getattr(delta, k, 0)
        return self.parser.feed(ids, delta.finished)

    def _usage(self) -> dict:
        p, n = len(self.chat.prompts), len(self.ids)
        return {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n,
                "completion_tokens_details": {"reasoning_tokens": self.parser.reasoning_tokens}}

    def _evidence(self, response: dict, choice: dict) -> None:
        if self.chat.return_token_ids:
            response["prompt_token_ids"] = self.chat.prompts
            response["hbm5"] = {**self.counters, "seed": self.chat.params["seed"],
                                "reasoning_effort": self.chat.effort}
            choice["token_ids"] = self.ids
            choice["verbatim"] = verbatim(self.tok, self.ids)

    def failure(self, response: dict) -> dict:
        """Keep any observed IDs on a failed audited request, even for malformed tool calls."""
        if self.chat.return_token_ids:
            observed = {"received_final": self.received_final}
            self._evidence(response, observed)
            response["observed"] = observed
        return response

    def result(self, disconnect_fd=-1) -> dict:
        self._consume(self.ticket.collect(disconnect_fd=disconnect_fd))
        choice = {"index": 0, "message": self.parser.message(),
                  "finish_reason": self.parser.finish_reason, "logprobs": None}
        response = {**self.meta, "object": "chat.completion", "choices": [choice],
                    "usage": self._usage()}
        self._evidence(response, choice)
        return response

    def events(self, disconnect_fd=-1):
        header = {**self.meta, "object": "chat.completion.chunk"}
        if self.chat.include_usage:
            header["usage"] = None

        def chunk(delta: dict, finish: str | None = None) -> dict:
            return {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": finish,
                                          "logprobs": None}]}

        yield chunk({"role": "assistant"})
        while self.parser.finish_reason is None:
            for delta in self._consume(self.ticket.next(disconnect_fd=disconnect_fd)):
                yield chunk(delta)
        final = chunk({}, self.parser.finish_reason)
        self._evidence(final, final["choices"][0])
        yield final
        if self.chat.include_usage:
            yield {**header, "choices": [], "usage": self._usage()}
