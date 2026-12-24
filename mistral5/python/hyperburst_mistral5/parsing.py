"""Incremental Tekken v15 output parsing for streamed and complete chat responses."""
from __future__ import annotations

import codecs
from dataclasses import dataclass, field
import json
import secrets
import string
from typing import Iterable

from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

TOKENS = {
    "[TOOL_CALLS]": 9, "[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13,
    "[ARGS]": 32, "[THINK]": 34, "[/THINK]": 35,
}
EOS, TOOL, ARGS, THINK, END_THINK = 2, 9, 32, 34, 35
_CONTROL = frozenset((EOS, TOOL, ARGS, THINK, END_THINK))


class _ThinkWatch:
    """Detect degenerate token and n-gram repetition loops inside [THINK] spans."""

    def __init__(self, prompt_ids: Iterable[int] = ()) -> None:
        p = tuple(prompt_ids)
        self._prompt_ng32 = (
            frozenset(p[i : i + 32] for i in range(len(p) - 31)) if len(p) >= 32 else frozenset()
        )
        self.reset()

    def reset(self) -> None:
        self._ids: list[int] = []
        self._run_id = -1
        self._run_len = 0
        self._ng32: dict[tuple[int, ...], int] = {}
        self._prior4: set[tuple[int, ...]] = set()
        self._prior4_cursor = 0
        self.looped = False

    def observe(self, token: int) -> None:
        if self.looped:
            return
        if token == self._run_id:
            self._run_len += 1
            if self._run_len >= 32:
                self.looped = True
                return
        else:
            self._run_id = token
            self._run_len = 1
        ids = self._ids
        ids.append(token)
        n = len(ids)
        if n >= 32:
            k32 = tuple(ids[n - 32 : n])
            c32 = self._ng32.get(k32, 0) + 1
            self._ng32[k32] = c32
            limit32 = 6 if k32 in self._prompt_ng32 else 4
            if c32 >= limit32:
                self.looped = True
                return
        if n >= 512 and (n & 127) == 0:
            # Check recent 16-gram concentration inside the trailing 2,048 reasoning tokens.
            win16 = ids[max(0, n - 2048) : n]
            seen16: dict[tuple[int, ...], int] = {}
            for i in range(len(win16) - 15):
                k16 = tuple(win16[i : i + 16])
                c16 = seen16.get(k16, 0) + 1
                if c16 >= 8:
                    self.looped = True
                    return
                seen16[k16] = c16
        if n >= 2560 and (n & 255) == 0:
            # Quasi-periodic rumination check: measure 4-gram novelty of the last 512 tokens vs earlier thinking.
            cutoff = n - 512
            while self._prior4_cursor + 4 <= cutoff:
                 idx = self._prior4_cursor
                 self._prior4.add(tuple(ids[idx : idx + 4]))
                 self._prior4_cursor += 1
            novel = 0
            total = 509
            for i in range(cutoff, n - 3):
                if tuple(ids[i : i + 4]) not in self._prior4:
                    novel += 1
            if novel * 100 < total * 8:
                self.looped = True


def check_tekken(tokenizer) -> None:
    t = tokenizer.instruct_tokenizer.tokenizer
    if (t.n_words != 262144 or t.eos_id != EOS or t.version.value != "v15"
            or any(t.get_special_token(name) != i for name, i in TOKENS.items())):
        raise ValueError("served checkpoint requires its exact Tekken v15 control tokens")


class InvalidOutput(RuntimeError):
    """A generated control sequence or tool argument violates the advertised protocol."""


def _tool_id() -> str:
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(9))


@dataclass
class _Call:
    name: str
    id: str = field(default_factory=_tool_id)
    args: list[str] = field(default_factory=list)

    def as_openai(self) -> dict:
        return {"type": "function", "id": self.id,
                "function": {"name": self.name, "arguments": "".join(self.args)}}

    def validate(self) -> None:
        def reject_constant(_: str):
            raise InvalidOutput("non-finite numeric tool argument")

        try:
            value = json.loads("".join(self.args), parse_constant=reject_constant)
        except (ValueError, RecursionError) as error:
            raise InvalidOutput("invalid JSON in generated tool arguments") from error
        if not isinstance(value, dict):
            raise InvalidOutput("generated tool arguments must be a JSON object")


class _StopBuffer:
    """Exact streaming stop-sequence matcher with minimal prefix holdback."""

    def __init__(self, stops: Iterable[str] = (), *, include_stop: bool = False):
        self._stops = tuple(dict.fromkeys(s for s in stops if s))
        self._max_len = max((len(s) for s in self._stops), default=0)
        self._include = include_stop
        self._pending = ""
        self.stopped = False

    @property
    def active(self) -> bool:
        return bool(self._stops)

    def feed(self, text: str, *, final: bool) -> tuple[str, bool]:
        if self.stopped:
            return "", True
        if not self._stops:
            return text, False
        buf = self._pending + text
        self._pending = ""
        if not buf:
            return "", False
        best_pos: int | None = None
        best_stop = ""
        for st in self._stops:
            idx = buf.find(st)
            if idx != -1 and (best_pos is None or idx < best_pos):
                best_pos = idx
                best_stop = st
        if not final and self._max_len > 1:
            start = max(0, len(buf) - (self._max_len - 1))
            limit = len(buf) if best_pos is None else min(len(buf), best_pos)
            for p in range(start, limit):
                tail = buf[p:]
                if any(len(st) > len(tail) and st.startswith(tail) for st in self._stops):
                    self._pending = tail
                    return buf[:p], False
        if best_pos is not None:
            self.stopped = True
            cut = best_pos + (len(best_stop) if self._include else 0)
            return buf[:cut], True
        return buf, False


class StreamParser:
    """Consume whole native deltas. Only special IDs can change the parser state.

    Byte fallback pieces may straddle native calls. Their UTF-8 decoder survives
    client chunk boundaries. A verbatim audit uses the separate original token IDs.
    """

    def __init__(self, tokenizer, tools: Iterable[str] = (), stop: Iterable[str] = (), *,
                 skip_special_tokens: bool = True, include_stop_str_in_output: bool = False,
                 watch_thinking: bool = False, prompt_ids: Iterable[int] = ()):
        check_tekken(tokenizer)
        self._tok = tokenizer.instruct_tokenizer.tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._tools = set(tools)
        self._stop = _StopBuffer(stop, include_stop=include_stop_str_in_output)
        self._skip_special = skip_special_tokens
        self._watch = _ThinkWatch(prompt_ids) if watch_thinking else None
        self._mode = "content"
        self._name = ""
        self._reason_tail: list[str] = []
        self._leading: list[str] = []
        self._content_seen = False
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._calls: list[_Call] = []
        self.finish_reason: str | None = None
        self.reasoning_tokens = 0

    @property
    def in_reasoning(self) -> bool:
        return self._mode == "reasoning"

    @property
    def think_looped(self) -> bool:
        return bool(self._watch is not None and self._watch.looped)

    def _begin_args(self, out: list[dict]) -> None:
        name = self._name.strip()
        if not name or name not in self._tools:
            raise InvalidOutput("model requested an undeclared or empty tool name")
        call = _Call(name)
        self._calls.append(call)
        self._mode = "arguments"
        self._name = ""
        out.append({"tool_calls": [{"index": len(self._calls) - 1, **call.as_openai()}]})

    def _emit_content(self, s: str, out: list[dict]) -> None:
        if not s:
            return
        if not self._text and not s.strip():
            self._leading.append(s)
            return
        if self._leading:
            s = "".join(self._leading) + s
            self._leading.clear()
        self._text.append(s)
        out.append({"content": s})

    def _finish_stop_match(self, out: list[dict]) -> None:
        if self._leading and not self._calls:
            lead = "".join(self._leading)
            self._leading.clear()
            self._text.append(lead)
            out.append({"content": lead})
        self.finish_reason = "stop"

    def _finalize_stop(self, out: list[dict]) -> bool:
        if self._mode != "content" or not self._stop.active:
            return False
        piece, hit = self._stop.feed("", final=True)
        self._emit_content(piece, out)
        if hit:
            self._finish_stop_match(out)
            return True
        return False

    def _plain(self, s: str, out: list[dict]) -> None:
        if not s:
            return
        if self._mode == "name":
            # Accept both v15 name[ARGS]{...} and the reference name{...} variant.
            name, brace, suffix = s.partition("{")
            self._name += name
            if len(self._name) > 1024:
                raise InvalidOutput("tool name exceeds protocol limit")
            if not brace:
                return
            self._begin_args(out)
            s = brace + suffix
        if self._mode == "arguments":
            self._calls[-1].args.append(s)
            out.append({"tool_calls": [{"index": len(self._calls) - 1,
                                         "function": {"arguments": s}}]})
        elif self._mode == "reasoning":
            body = s.rstrip()
            if body:
                delta = "".join(self._reason_tail) + body
                self._reason_tail.clear()
                self._reasoning.append(delta)
                out.append({"reasoning": delta, "reasoning_content": delta})
            if len(body) < len(s):
                self._reason_tail.append(s[len(body):])
        else:
            if self._stop.active:
                if not self._content_seen and not self._stop.stopped:
                    stripped = s.lstrip()
                    if not stripped:
                        self._leading.append(s)
                        return
                    if len(stripped) < len(s):
                        self._leading.append(s[: len(s) - len(stripped)])
                        s = stripped
                    self._content_seen = True
                piece, hit = self._stop.feed(s, final=False)
                self._emit_content(piece, out)
                if hit:
                    self._finish_stop_match(out)
            else:
                self._emit_content(s, out)

    def _control(self, token: int, out: list[dict]) -> None:
        if token in (THINK, END_THINK):
            if self._mode in ("name", "arguments"):
                raise InvalidOutput("unexpected reasoning token in tool call")
            if token == END_THINK:
                self._reason_tail.clear()
                if self._watch is not None:
                    self._watch.reset()
            self._mode = "reasoning" if token == THINK else "content"
        elif token == TOOL:
            if not self._tools:
                raise InvalidOutput("model emitted a tool call without available tools")
            if self._mode == "name":
                raise InvalidOutput("incomplete tool call")
            if self._mode == "arguments":
                self._calls[-1].validate()
            self._reason_tail.clear()
            self._leading.clear()
            self._content_seen = False
            if self._watch is not None:
                self._watch.reset()
            self._mode = "name"
        elif token == ARGS:
            if self._mode != "name":
                raise InvalidOutput("unexpected [ARGS] token")
            self._begin_args(out)

    def feed(self, ids: list[int], finished: bool) -> list[dict]:
        """Emit OpenAI deltas in order. The last native delta includes EOS if sampled."""
        if self.finish_reason is not None:
            raise InvalidOutput("output after completion")
        out: list[dict] = []
        pending = bytearray()
        ended = False
        for i, token in enumerate(ids):
            if token in _CONTROL:
                if token == EOS and (not finished or i + 1 != len(ids)):
                    raise InvalidOutput("nonterminal EOS")
                self._plain(self._utf8.decode(bytes(pending), final=True), out)
                self._utf8.reset()
                pending.clear()
                if self.finish_reason is not None or self._finalize_stop(out):
                    return out
                if token == EOS:
                    ended = True
                else:
                    self._control(token, out)
            elif self._skip_special and 0 <= token < self._tok.num_special_tokens:
                if pending:
                    self._plain(self._utf8.decode(bytes(pending), final=True), out)
                    self._utf8.reset()
                    pending.clear()
                    if self.finish_reason is not None:
                        return out
                continue
            else:
                pending.extend(self._tok.id_to_byte_piece(
                    token, special_token_policy=SpecialTokenPolicy.KEEP))
                if self._mode == "reasoning":
                    self.reasoning_tokens += 1
                    if self._watch is not None:
                        self._watch.observe(token)
        self._plain(self._utf8.decode(bytes(pending), final=finished), out)
        if self.finish_reason is not None:
            return out
        if finished:
            if self._finalize_stop(out):
                return out
            if self._leading and not self._calls:
                s = "".join(self._leading)
                self._leading.clear()
                self._text.append(s)
                out.append({"content": s})
            if ended and self._mode == "name":
                raise InvalidOutput("tool call ended before its arguments")
            if ended and self._mode == "arguments":
                self._calls[-1].validate()
            if not ended and self._mode == "name" and self._name:
                # Never invoke an unfinished tool. Keep a truncated name visible as text.
                s = "[TOOL_CALLS]" + self._name
                self._text.append(s)
                out.append({"content": s})
            self.finish_reason = ("tool_calls" if self._calls else "stop") if ended else "length"
        return out

    def message(self) -> dict:
        if self.finish_reason is None:
            raise RuntimeError("message requested before completion")
        response = {"role": "assistant", "content": "".join(self._text) or None}
        if self._reasoning:
            reasoning = "".join(self._reasoning)
            response["reasoning"] = reasoning
            response["reasoning_content"] = reasoning
        if self._calls:
            response["tool_calls"] = [call.as_openai() for call in self._calls]
        return response


class TextStreamParser:
    """Incremental Tekken v15 raw text decoder for /v1/completions with stop holdback."""

    in_reasoning = False
    think_looped = False

    def __init__(self, tokenizer, stop: Iterable[str] = (), *,
                 skip_special_tokens: bool = True, include_stop_str_in_output: bool = False):
        check_tekken(tokenizer)
        self._tok = tokenizer.instruct_tokenizer.tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._stop = _StopBuffer(stop, include_stop=include_stop_str_in_output)
        self._skip_special = skip_special_tokens
        self._text: list[str] = []
        self.finish_reason: str | None = None
        self.reasoning_tokens = 0

    def _emit(self, raw: str, *, final: bool, out: list[str]) -> bool:
        piece, hit = self._stop.feed(raw, final=final)
        if piece:
            self._text.append(piece)
            out.append(piece)
        if hit:
            self.finish_reason = "stop"
            return True
        return False

    def feed(self, ids: list[int], finished: bool) -> list[str]:
        if self.finish_reason is not None:
            raise InvalidOutput("output after completion")
        out: list[str] = []
        pending = bytearray()
        ended = False
        policy = SpecialTokenPolicy.IGNORE if self._skip_special else SpecialTokenPolicy.KEEP
        for i, token in enumerate(ids):
            if token == EOS:
                if not finished or i + 1 != len(ids):
                    raise InvalidOutput("nonterminal EOS")
                ended = True
                break
            if self._skip_special and 0 <= token < self._tok.num_special_tokens:
                if pending:
                    raw = self._utf8.decode(bytes(pending), final=True)
                    self._utf8.reset()
                    pending.clear()
                    if self._emit(raw, final=False, out=out):
                        return out
                continue
            pending.extend(self._tok.id_to_byte_piece(token, special_token_policy=policy))
        raw = self._utf8.decode(bytes(pending), final=finished or ended)
        if ended:
            self._utf8.reset()
        if self._emit(raw, final=finished or ended, out=out):
            return out
        if finished:
            self.finish_reason = "stop" if ended else "length"
        return out

    def text(self) -> str:
        if self.finish_reason is None:
            raise RuntimeError("text requested before completion")
        return "".join(self._text)
