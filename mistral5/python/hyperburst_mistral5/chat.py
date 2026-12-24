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
from .parsing import END_THINK, EOS, InvalidOutput, StreamParser, THINK, TOOL, TextStreamParser, check_tekken
_HISTORY_FIELDS = frozenset((
    "valid_proposals", "source_rounds", "source_displaced", "source_votes",
    "source_accepted", "source_deferred", "source_checked", "source_offmap", "source_offmap_hits",
))
MAX_CONTEXT = 1 << 20
VOCAB_SIZE = 262144
MAX_IMAGES = 8
MAX_PIXELS = 24_000_000
_DEFAULT_THINK_BUDGET = {"low": 4096, "high": 16384, "max": 63488}
_COMMON_FIELDS = {
    "model", "stream", "stream_options", "max_tokens", "max_completion_tokens",
    "temperature", "top_p", "min_p", "top_k", "seed", "n", "stop", "stop_token_ids",
    "logprobs", "top_logprobs", "return_token_ids", "user", "extra_body",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "logit_bias",
    "store", "metadata", "service_tier", "prompt_cache_key", "safety_identifier",
    "skip_special_tokens", "spaces_between_special_tokens", "ignore_eos",
    "include_stop_str_in_output",
}
_FIELDS = _COMMON_FIELDS | {
    "messages", "tools", "tool_choice", "parallel_tool_calls", "reasoning_effort",
    "response_format", "chat_template_kwargs", "reasoning", "include_reasoning",
    "thinking_token_budget", "reasoning_budget_tokens", "answer_room",
}
_COMPLETION_FIELDS = _COMMON_FIELDS | {
    "prompt", "suffix", "echo", "best_of",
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


def _top_p(value) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value > 1:
        raise BadRequest("invalid top_p")
    return 1.0 if value <= 0 else float(value)


def _boolean(value, name: str) -> bool:
    if type(value) is not bool:
        raise BadRequest(f"{name} must be a boolean")
    return value


def _parse_stop(value) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and len(value) <= 64 and all(isinstance(s, str) for s in value):
        return tuple(dict.fromkeys(s for s in value if s))
    raise BadRequest("stop must be a string or an array of up to 64 strings")


def _unpack_spec(spec: dict, allowed: set[str]) -> dict:
    if not isinstance(spec, dict):
        raise BadRequest("expected a JSON object")
    extra_body = spec.get("extra_body")
    if extra_body is not None:
        if not isinstance(extra_body, dict):
            raise BadRequest("extra_body must be an object")
        args = {k: v for k, v in extra_body.items() if v is not None}
        for k, v in spec.items():
            if k != "extra_body" and v is not None:
                args[k] = v
    else:
        args = {k: v for k, v in spec.items() if v is not None}
    unknown = sorted(args.keys() - allowed)
    if unknown:
        raise BadRequest("unsupported fields " + ", ".join(unknown))
    return args


def _requested_token_limit(args: dict) -> int | None:
    mct = args.get("max_completion_tokens")
    mt = args.get("max_tokens")
    if mct is not None and type(mct) is not int:
        raise BadRequest("max_completion_tokens must be an integer")
    if mt is not None and type(mt) is not int:
        raise BadRequest("max_tokens must be an integer")
    if mct is not None and mct > 0:
        limit = mct
    elif mt is not None and mt > 0:
        limit = mt
    else:
        return None
    if limit >= MAX_CONTEXT:
        raise BadRequest("invalid completion token limit")
    return limit


def parse_answer_room(value) -> str | int:
    if value == "auto":
        return "auto"
    if type(value) is int and 0 <= value < MAX_CONTEXT:
        return value
    raise BadRequest("answer_room must be 'auto' or a non-negative integer")


def _parse_thinking_budget(args: dict) -> int | None:
    tb = args.get("thinking_token_budget")
    rb = args.get("reasoning_budget_tokens")
    if tb is not None and (type(tb) is not int or tb < -1 or tb >= MAX_CONTEXT):
        raise BadRequest("thinking_token_budget must be an integer >= -1")
    if rb is not None and (type(rb) is not int or rb < -1 or rb >= MAX_CONTEXT):
        raise BadRequest("reasoning_budget_tokens must be an integer >= -1")
    raw = tb if tb is not None else rb
    if raw is None:
        return None
    return 0 if raw <= 0 else raw


def _validate_common(args: dict, *, is_chat: bool) -> tuple[
    str, tuple[str, ...], bool, bool, bool, bool, bool, int | None, dict
]:
    model = args.get("model", MODEL_ID)
    if not isinstance(model, str) or not model.strip():
        raise BadRequest("model must be a nonempty string")
    if args.get("n", 1) != 1 or type(args.get("n", 1)) is not int:
        raise BadRequest("only one choice per request is supported")
    if is_chat:
        if args.get("logprobs", False) is not False:
            raise BadRequest("logprobs is unsupported")
    else:
        lp = args.get("logprobs", False)
        if lp not in (False, 0) or (lp == 0 and type(lp) not in (int, bool)):
            raise BadRequest("logprobs is unsupported")
        if args.get("best_of", 1) != 1 or type(args.get("best_of", 1)) is not int:
            raise BadRequest("only best_of=1 is supported")
        if _boolean(args.get("echo", False), "echo"):
            raise BadRequest("echo=true is unsupported")
        suffix = args.get("suffix", "")
        if not isinstance(suffix, str) or suffix:
            raise BadRequest("suffix is unsupported")
    top_lp = args.get("top_logprobs", 0)
    if top_lp != 0 or type(top_lp) is not int:
        raise BadRequest("top_logprobs is unsupported")
    for pen in ("frequency_penalty", "presence_penalty"):
        if pen in args:
            val = args[pen]
            if type(val) not in (int, float) or not math.isfinite(val) or not -2.0 <= val <= 2.0:
                raise BadRequest(f"invalid {pen}")
            if val != 0:
                raise BadRequest(f"nonzero {pen} is unsupported")
    if "repetition_penalty" in args:
        rep = args["repetition_penalty"]
        if type(rep) not in (int, float) or not math.isfinite(rep) or not 0.0 < rep <= 10.0:
            raise BadRequest("invalid repetition_penalty")
        if rep != 1.0:
            raise BadRequest("non-unit repetition_penalty is unsupported")
    if "logit_bias" in args:
        lb = args["logit_bias"]
        if not isinstance(lb, dict):
            raise BadRequest("logit_bias must be an object")
        if lb:
            raise BadRequest("nonempty logit_bias is unsupported")
    if "metadata" in args and not isinstance(args["metadata"], dict):
        raise BadRequest("metadata must be an object")
    if "store" in args:
        _boolean(args["store"], "store")
    for sk in ("user", "service_tier", "prompt_cache_key", "safety_identifier"):
        if sk in args and not isinstance(args[sk], str):
            raise BadRequest(f"{sk} must be a string")
    if "spaces_between_special_tokens" in args:
        _boolean(args["spaces_between_special_tokens"], "spaces_between_special_tokens")
    if _boolean(args.get("ignore_eos", False), "ignore_eos"):
        raise BadRequest("ignore_eos=true is unsupported")
    if "stop_token_ids" in args:
        st_ids = args["stop_token_ids"]
        if not isinstance(st_ids, list) or any(type(x) is not int or x != EOS for x in st_ids):
            raise BadRequest("custom stop_token_ids are unsupported; use stop strings")
    stop = _parse_stop(args.get("stop"))
    skip_special = _boolean(args.get("skip_special_tokens", True), "skip_special_tokens")
    include_stop = _boolean(args.get("include_stop_str_in_output", False), "include_stop_str_in_output")
    stream = _boolean(args.get("stream", False), "stream")
    opts = args.get("stream_options", {})
    if (not isinstance(opts, dict)
            or set(opts) - {"include_usage", "continuous_usage_stats"}
            or (opts and not stream)):
        raise BadRequest("invalid stream_options")
    if "continuous_usage_stats" in opts:
        if _boolean(opts["continuous_usage_stats"], "continuous_usage_stats"):
            raise BadRequest("continuous_usage_stats=true is unsupported")
    raw_include_usage = opts.get("include_usage", False)
    include_usage = False if raw_include_usage is None else _boolean(raw_include_usage, "include_usage")
    return_ids = _boolean(args.get("return_token_ids", False), "return_token_ids")
    requested_limit = _requested_token_limit(args)
    seed = args["seed"] if "seed" in args else secrets.randbits(64)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise BadRequest("seed must be an unsigned 64-bit integer")
    params = {
        "temperature": _number(args.get("temperature", 1), "temperature", 2),
        "top_p": _top_p(args.get("top_p", 1)),
        "min_p": _number(args.get("min_p", 0.005), "min_p", 1),
        "seed": seed,
        "eos_token": EOS,
    }
    if "top_k" in args:
        k = args["top_k"]
        if type(k) is not int or not 0 <= k <= VOCAB_SIZE:
            raise BadRequest("top_k must be an integer from 0 through 262144")
        params["top_k"] = k
    return (
        model, stop, stream, include_usage, return_ids,
        skip_special, include_stop, requested_limit, params,
    )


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
            if msg["role"] == "assistant" and part.get("type") == "thinking" and isinstance(part.get("thinking"), str):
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
    stop: tuple[str, ...] = ()
    skip_special_tokens: bool = True
    include_stop_str_in_output: bool = False
    think_budget: int | None = None
    watch_thinking: bool = False


class Service:
    """Tokenization and optional image projection only, with no generation callbacks."""

    def __init__(self, engine, *, vision: str = "cpu", tok=None, answer_room: str | int = "auto"):
        if vision not in ("cpu", "cuda", "off"):
            raise ValueError("invalid vision mode")
        try:
            self.answer_room = parse_answer_room(answer_room)
        except BadRequest as e:
            raise ValueError(str(e)) from e
        self.engine = engine
        self.tokenizer = tok if tok is not None else tokenizer()
        check_tekken(self.tokenizer)
        self.vision = vision
        self._tower = None
        self._vision_lock = Lock()
        self._prompt_lock = Lock()
        self._prompts = OrderedDict()
        self.created = int(time.time())

    def _context_budget(self) -> int:
        raw = getattr(self.engine, "max_context_tokens", MAX_CONTEXT)
        if type(raw) is int and 0 < raw <= MAX_CONTEXT:
            return raw
        return MAX_CONTEXT

    def _resolve_limit(self, ids: list[int], requested_limit: int | None) -> int:
        budget = self._context_budget()
        if not ids or len(ids) >= budget:
            raise BadRequest("prompt exceeds configured context token limit")
        if requested_limit is None:
            return budget - len(ids)
        if len(ids) + requested_limit > MAX_CONTEXT:
            raise BadRequest("prompt and completion exceed the 1,048,576 token limit")
        return requested_limit

    def _resolve_think_guard(
        self,
        args: dict,
        *,
        effort: str,
        return_ids: bool,
        requested_limit: int | None,
        max_new: int,
    ) -> tuple[int | None, bool]:
        req_budget = _parse_thinking_budget(args)
        room = parse_answer_room(args["answer_room"]) if "answer_room" in args else self.answer_room
        if effort == "none":
            return None, False
        explicit = (
            "thinking_token_budget" in args
            or "reasoning_budget_tokens" in args
            or "answer_room" in args
        )
        if return_ids and not explicit:
            return None, False
        if req_budget == 0:
            return None, True
        candidates: list[int] = []
        if req_budget is not None and req_budget > 0:
            candidates.append(req_budget)
        if room == "auto":
            if requested_limit is not None and max_new >= 128:
                reserve = min(max(512, max_new // 4), max_new // 2, 2048)
                candidates.append(max(1, max_new - reserve))
            if req_budget is None:
                ceiling = _DEFAULT_THINK_BUDGET[effort]
                if max_new > ceiling + 64:
                    candidates.append(ceiling)
        elif isinstance(room, int) and room > 0 and max_new > 1:
            candidates.append(max(1, max_new - room))
        if not candidates or max_new <= 2:
            return None, True
        return min(min(candidates), max_new - 2), True

    def prepare(self, spec: dict) -> Chat:
        args = _unpack_spec(spec, _FIELDS)
        (
            model, stop, stream, include_usage, return_ids,
            skip_special, include_stop, requested_limit, params,
        ) = _validate_common(args, is_chat=True)
        if args.get("response_format", {"type": "text"}) != {"type": "text"}:
            raise BadRequest("only text response_format is supported")
        if "parallel_tool_calls" in args:
            _boolean(args["parallel_tool_calls"], "parallel_tool_calls")
        if "include_reasoning" in args:
            _boolean(args["include_reasoning"], "include_reasoning")
        if args.get("tool_choice", "auto") not in ("auto", "none"):
            raise BadRequest("tool_choice must be auto or none")
        effort = args.get("reasoning_effort")
        if "reasoning" in args:
            r_obj = args["reasoning"]
            if not isinstance(r_obj, dict):
                raise BadRequest("reasoning must be an object")
            if effort is None and r_obj.get("effort") is not None:
                effort = r_obj["effort"]
        if "chat_template_kwargs" in args:
            ckw = args["chat_template_kwargs"]
            if not isinstance(ckw, dict):
                raise BadRequest("chat_template_kwargs must be an object")
            if effort is None and ckw.get("reasoning_effort") is not None:
                effort = ckw["reasoning_effort"]
            if "enable_thinking" in ckw and ckw["enable_thinking"] is not None:
                if not _boolean(ckw["enable_thinking"], "enable_thinking"):
                    effort = "none"
            elif "thinking" in ckw and ckw["thinking"] is not None:
                if not _boolean(ckw["thinking"], "thinking"):
                    effort = "none"
        if effort is None:
            effort = "high"
        if effort == "medium":
            effort = "high"
        if effort not in ("none", "low", "high", "max"):
            raise BadRequest("reasoning_effort must be none, low, high or max")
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
        params["max_new_tokens"] = self._resolve_limit(ids, requested_limit)
        think_budget, watch_thinking = self._resolve_think_guard(
            args,
            effort=effort,
            return_ids=return_ids,
            requested_limit=requested_limit,
            max_new=params["max_new_tokens"],
        )
        if n_images:
            with self._vision_lock:
                if self._tower is None:
                    from .vision import Pixtral
                    self._tower = Pixtral(self.vision)
                try:
                    pos, raw = self._tower.project(ids, encoded.images)
                except ValueError as e:
                    raise BadRequest(str(e)) from e
            params.update(image_positions=pos, image_bf16=raw)
        return Chat(
            model, ids, params, names, effort, stream, include_usage, return_ids,
            stop=stop, skip_special_tokens=skip_special, include_stop_str_in_output=include_stop,
            think_budget=think_budget, watch_thinking=watch_thinking,
        )

    def prepare_completion(self, spec: dict) -> Chat:
        args = _unpack_spec(spec, _COMPLETION_FIELDS)
        (
            model, stop, stream, include_usage, return_ids,
            skip_special, include_stop, requested_limit, params,
        ) = _validate_common(args, is_chat=False)
        if "prompt" not in args:
            raise BadRequest("prompt is required")
        prompt = args["prompt"]
        tk = self.tokenizer.instruct_tokenizer.tokenizer
        if isinstance(prompt, str):
            ids = list(tk.encode(prompt, bos=True, eos=False))
        elif isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
            ids = list(tk.encode(prompt[0], bos=True, eos=False))
        elif isinstance(prompt, list) and prompt and all(type(x) is int for x in prompt):
            if any(not 0 <= x < VOCAB_SIZE for x in prompt):
                raise BadRequest("invalid Tekken token ID in prompt")
            ids = list(prompt)
        elif (isinstance(prompt, list) and len(prompt) == 1
              and isinstance(prompt[0], list) and prompt[0]
              and all(type(x) is int for x in prompt[0])):
            if any(not 0 <= x < VOCAB_SIZE for x in prompt[0]):
                raise BadRequest("invalid Tekken token ID in prompt")
            ids = list(prompt[0])
        elif (isinstance(prompt, list) and len(prompt) > 1
              and (all(isinstance(x, str) for x in prompt)
                   or all(isinstance(x, list) for x in prompt))):
            raise BadRequest("batch prompts with multiple entries are unsupported; submit concurrent requests")
        else:
            raise BadRequest("prompt must be a string, token ID array, or single-element prompt array")
        params["max_new_tokens"] = self._resolve_limit(ids, requested_limit)
        return Chat(
            model, ids, params, (), "none", stream, include_usage, return_ids,
            stop=stop, skip_special_tokens=skip_special, include_stop_str_in_output=include_stop,
        )

    def _submit(self, chat: Chat):
        budget = self._context_budget()
        if len(chat.prompts) >= budget:
            raise BadRequest("request exceeds configured page budget")
        chat.params["max_new_tokens"] = min(chat.params["max_new_tokens"], budget - len(chat.prompts))
        if chat.think_budget is not None:
            if chat.params["max_new_tokens"] <= 2:
                chat.think_budget = None
            elif chat.think_budget > chat.params["max_new_tokens"] - 2:
                chat.think_budget = chat.params["max_new_tokens"] - 2
        try:
            ticket = self.engine.submit(chat.prompts, **chat.params)
        except ValueError as e:
            raise BadRequest(str(e)) from e
        # The native copy owns the image data throughout prefill.
        chat.params.pop("image_bf16", None)
        return ticket

    def _submit_continuation(self, prompts: list[int], params: dict):
        budget = self._context_budget()
        if len(prompts) >= budget:
            raise BadRequest("request exceeds configured page budget")
        run_params = {**params, "max_new_tokens": min(params["max_new_tokens"], budget - len(prompts))}
        try:
            return self.engine.submit(prompts, **run_params)
        except ValueError as e:
            raise BadRequest(str(e)) from e

    def start(self, spec: dict):
        chat = self.prepare(spec)
        image_bf16 = chat.params.get("image_bf16") if (chat.watch_thinking or chat.think_budget is not None) else None
        return Completion(
            self.tokenizer,
            chat,
            self._submit(chat),
            submit_continuation=self._submit_continuation,
            image_bf16=image_bf16,
        )

    def start_completion(self, spec: dict):
        comp = self.prepare_completion(spec)
        return TextCompletion(self.tokenizer, comp, self._submit(comp))


class Completion:
    """Only the HTTP client drains native results. A slow client never paces the engine."""

    def __init__(self, tok, chat: Chat, ticket, *, submit_continuation=None, image_bf16=None):
        self.tok = tok
        self.chat = chat
        self.ticket = ticket
        self._submit_continuation = submit_continuation
        self._image_bf16 = image_bf16
        self._think_closed_early = False
        self.parser = StreamParser(
            tok, chat.tools, chat.stop,
            skip_special_tokens=chat.skip_special_tokens,
            include_stop_str_in_output=chat.include_stop_str_in_output,
            watch_thinking=chat.watch_thinking,
            prompt_ids=chat.prompts if chat.watch_thinking else (),
        )
        self.meta = {"id": "chatcmpl-" + secrets.token_hex(16), "created": int(time.time()),
                     "model": chat.model}
        self.ids: list[int] = []
        self.received_final = False
        self.counters = {"rounds": 0, "proposed": 0, "accepted": 0}

    def _record_counters(self, delta, n_ids: int) -> None:
        for k in ("rounds", "proposed", "accepted"):
            self.counters[k] += getattr(delta, k)
        policy = getattr(delta, "history_policy", "off")
        if policy != "off":
            if (policy not in ("vote4", "switch8") or
                    self.counters.get("history_policy", policy if n_ids == len(self.ids) else "off") != policy):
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

    def _consume(self, delta):
        if delta is None:
            raise InvalidOutput("generation terminated without a final delta")
        ids = delta.tokens
        self.ids.extend(ids)
        self.received_final = delta.finished
        if delta.finished and (not self.ids or (self.ids[-1] != EOS and
                len(self.ids) != self.chat.params["max_new_tokens"])):
            raise InvalidOutput("inconsistent generation length")
        self._record_counters(delta, len(ids))
        out = self.parser.feed(ids, delta.finished)
        if not self.parser.in_reasoning or delta.finished:
            self._image_bf16 = None
        return out

    def _trim_for_think_budget(self, ids: list[int]) -> tuple[list[int], bool]:
        budget = self.chat.think_budget
        if (
            self._think_closed_early
            or self._submit_continuation is None
            or budget is None
            or not ids
            or END_THINK in ids
            or EOS in ids
            or TOOL in ids
        ):
            return ids, False
        in_reas = self.parser.in_reasoning
        if not in_reas and not (not self.ids and ids[0] == THINK):
            return ids, False
        lead = 1 if (not in_reas and ids[0] == THINK) else 0
        body_len = len(ids) - lead
        already = self.parser.reasoning_tokens
        if already + body_len < budget:
            return ids, False
        max_keep = self.chat.params["max_new_tokens"] - len(self.ids) - 2
        if max_keep < 1:
            return ids, False
        keep = min(max(1, lead + max(0, budget - already)), len(ids), max_keep)
        return ids[:keep], True

    def _close_thinking_and_continue(self) -> list[dict]:
        self._think_closed_early = True
        self.ticket.cancel()
        self.ids.append(END_THINK)
        out = self.parser.feed([END_THINK], False)
        rem = self.chat.params["max_new_tokens"] - len(self.ids)
        cont_params = {**self.chat.params, "max_new_tokens": rem}
        if "image_positions" in cont_params and self._image_bf16 is not None:
            cont_params["image_bf16"] = self._image_bf16
        self._image_bf16 = None
        self.ticket = self._submit_continuation(self.chat.prompts + self.ids, cont_params)
        self.received_final = False
        return out

    def _step(self, disconnect_fd: int) -> list[dict]:
        delta = self.ticket.next(disconnect_fd=disconnect_fd)
        if delta is None:
            raise InvalidOutput("generation terminated without a final delta")
        kept, budget_hit = self._trim_for_think_budget(list(delta.tokens))
        if budget_hit:
            self.ids.extend(kept)
            self._record_counters(delta, len(kept))
            out = self.parser.feed(kept, False)
            if self.parser.finish_reason is None and self.parser.in_reasoning:
                out.extend(self._close_thinking_and_continue())
            return out
        out = self._consume(delta)
        if (
            not self._think_closed_early
            and self._submit_continuation is not None
            and not self.received_final
            and self.parser.finish_reason is None
            and self.parser.in_reasoning
            and (
                self.parser.think_looped
                or (self.chat.think_budget is not None and self.parser.reasoning_tokens >= self.chat.think_budget)
            )
            and self.chat.params["max_new_tokens"] - len(self.ids) >= 2
        ):
            out.extend(self._close_thinking_and_continue())
        return out

    def _use_step_loop(self) -> bool:
        return bool(
            self.chat.stop
            or (
                self._submit_continuation is not None
                and (self.chat.watch_thinking or self.chat.think_budget is not None)
            )
        )

    def _drain_sync(self, disconnect_fd: int) -> None:
        if not self._use_step_loop():
            self._consume(self.ticket.collect(disconnect_fd=disconnect_fd))
            return
        while self.parser.finish_reason is None:
            self._step(disconnect_fd)
        if not self.received_final:
            self.ticket.cancel()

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
        self._drain_sync(disconnect_fd)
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
            for delta in self._step(disconnect_fd):
                yield chunk(delta)
        if not self.received_final:
            self.ticket.cancel()
        final = chunk({}, self.parser.finish_reason)
        self._evidence(final, final["choices"][0])
        yield final
        if self.chat.include_usage:
            yield {**header, "choices": [], "usage": self._usage()}


class TextCompletion(Completion):
    """Raw untemplated OpenAI /v1/completions stream and synchronous collector."""

    def __init__(self, tok, chat: Chat, ticket):
        self.tok = tok
        self.chat = chat
        self.ticket = ticket
        self._submit_continuation = None
        self._image_bf16 = None
        self._think_closed_early = False
        self.parser = TextStreamParser(
            tok, chat.stop, skip_special_tokens=chat.skip_special_tokens,
            include_stop_str_in_output=chat.include_stop_str_in_output,
        )
        self.meta = {"id": "cmpl-" + secrets.token_hex(16), "created": int(time.time()),
                     "model": chat.model}
        self.ids: list[int] = []
        self.received_final = False
        self.counters = {"rounds": 0, "proposed": 0, "accepted": 0}

    def _usage(self) -> dict:
        p, n = len(self.chat.prompts), len(self.ids)
        return {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n}

    def result(self, disconnect_fd=-1) -> dict:
        self._drain_sync(disconnect_fd)
        choice = {"text": self.parser.text(), "index": 0, "logprobs": None,
                  "finish_reason": self.parser.finish_reason}
        response = {**self.meta, "object": "text_completion", "choices": [choice],
                    "usage": self._usage()}
        self._evidence(response, choice)
        return response

    def events(self, disconnect_fd=-1):
        header = {**self.meta, "object": "text_completion"}
        if self.chat.include_usage:
            header["usage"] = None

        def chunk(text: str, finish: str | None = None) -> dict:
            return {**header, "choices": [{"text": text, "index": 0, "logprobs": None,
                                          "finish_reason": finish}]}

        while self.parser.finish_reason is None:
            for piece in self._consume(self.ticket.next(disconnect_fd=disconnect_fd)):
                yield chunk(piece)
        if not self.received_final:
            self.ticket.cancel()
        final = chunk("", self.parser.finish_reason)
        self._evidence(final, final["choices"][0])
        yield final
        if self.chat.include_usage:
            yield {**header, "choices": [], "usage": self._usage()}
