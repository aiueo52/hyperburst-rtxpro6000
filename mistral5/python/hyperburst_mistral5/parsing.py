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


class StreamParser:
    """Consume whole native deltas. Only special IDs can change the parser state.

    Byte fallback pieces may straddle native calls. Their UTF-8 decoder survives
    client chunk boundaries. A verbatim audit uses the separate original token IDs.
    """

    def __init__(self, tokenizer, tools: Iterable[str] = ()):
        check_tekken(tokenizer)
        self._tok = tokenizer.instruct_tokenizer.tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._tools = set(tools)
        self._mode = "content"
        self._name = ""
        self._reason_tail: list[str] = []
        self._leading: list[str] = []
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._calls: list[_Call] = []
        self.finish_reason: str | None = None
        self.reasoning_tokens = 0

    def _begin_args(self, out: list[dict]) -> None:
        name = self._name.strip()
        if not name or name not in self._tools:
            raise InvalidOutput("model requested an undeclared or empty tool name")
        call = _Call(name)
        self._calls.append(call)
        self._mode = "arguments"
        self._name = ""
        out.append({"tool_calls": [{"index": len(self._calls) - 1, **call.as_openai()}]})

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
                out.append({"reasoning": delta})
            if len(body) < len(s):
                self._reason_tail.append(s[len(body):])
        else:
            if not self._text and not s.strip():
                self._leading.append(s)
                return
            if self._leading:
                s = "".join(self._leading) + s
                self._leading.clear()
            self._text.append(s)
            out.append({"content": s})

    def _control(self, token: int, out: list[dict]) -> None:
        if token in (THINK, END_THINK):
            if self._mode in ("name", "arguments"):
                raise InvalidOutput("unexpected reasoning token in tool call")
            if token == END_THINK:
                self._reason_tail.clear()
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
                self._plain(self._utf8.decode(bytes(pending), final=True), out)
                self._utf8.reset()
                pending.clear()
                if token == EOS:
                    if not finished or i + 1 != len(ids):
                        raise InvalidOutput("nonterminal EOS")
                    ended = True
                else:
                    self._control(token, out)
            else:
                pending.extend(self._tok.id_to_byte_piece(
                    token, special_token_policy=SpecialTokenPolicy.KEEP))
                if self._mode == "reasoning":
                    self.reasoning_tokens += 1
        self._plain(self._utf8.decode(bytes(pending), final=finished), out)
        if finished:
            if self._leading and not self._calls:
                s = "".join(self._leading)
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
            response["reasoning"] = "".join(self._reasoning)
        if self._calls:
            response["tool_calls"] = [call.as_openai() for call in self._calls]
        return response
