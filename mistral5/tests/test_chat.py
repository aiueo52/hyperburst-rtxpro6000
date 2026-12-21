"""Socket-free HTTP & OpenAI chat request tests on CPU (0 model shards required)."""
from __future__ import annotations

from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from hyperburst_mistral5.chat import BadRequest, MODEL_ID, MODEL_NAME, Service
from hyperburst_mistral5.model_config import model_dir, verbatim
from hyperburst_mistral5.server import _Handler

USER = [{"role": "user", "content": "What is the weather in Tokyo?"}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Read local weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def encode(tok, text: str) -> list[int]:
    return tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False)


def tool_sequence(tok):
    raw = '{"city":"東京🦊","punctuation":["}", "\\\"", "[TOOL_CALLS]"]}'
    json.loads(raw)
    seq = [
        34,
        *encode(tok, "Context 🦊  抜粋 \n"),
        35,
        *encode(tok, " \t"),
        9,
        *encode(tok, "weather"),
        32,
        *encode(tok, raw),
        9,
        *encode(tok, 'weather{"city":"Paris"}'),
        2,
    ]
    return seq, raw


def reconstruct(events):
    content, reasoning, calls = "", "", []
    for event in events:
        content += event.get("content", "")
        reasoning += event.get("reasoning", "")
        for part in event.get("tool_calls", []):
            i = part["index"]
            if "id" in part:
                assert i == len(calls) and part["type"] == "function"
                calls.append(
                    {
                        "type": "function",
                        "id": part["id"],
                        "function": {"name": part["function"]["name"], "arguments": ""},
                    }
                )
            calls[i]["function"]["arguments"] += part["function"]["arguments"]
    message = {"role": "assistant", "content": content or None}
    if reasoning:
        message["reasoning"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message


def test_model_dir_requires_env(monkeypatch):
    monkeypatch.delenv("HBM5_MODEL_PATH", raising=False)
    monkeypatch.delenv("TARGET_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="HBM5_MODEL_PATH"):
        model_dir()
    monkeypatch.setenv("TARGET_MODEL", "/tmp/example-m5-dir")
    assert str(model_dir()) == "/tmp/example-m5-dir"
    monkeypatch.setenv("HBM5_MODEL_PATH", "/tmp/override-m5-dir")
    assert str(model_dir()) == "/tmp/override-m5-dir"


@pytest.mark.parametrize("effort", ["none", "low", "high", "max"])
def test_reasoning_efforts_and_prompt_cache(tok, effort):
    s = Service(None, tok=tok)
    chat = s.prepare({"messages": USER, "reasoning_effort": effort, "model": MODEL_NAME})
    assert chat.effort == effort
    assert chat.params["min_p"] == 0.005 and chat.params["top_p"] == chat.params["temperature"] == 1.0
    if effort == "none":
        assert chat.prompts[-2:] == [34, 35]
    assert s.prepare({"messages": USER}).effort == "high"
    assert s.prepare({"messages": USER, "model": "hyperburst-mistral-5-nano"}).model == "hyperburst-mistral-5-nano"
    # Verify 128-entry LRU eviction in prompt cache.
    for idx in range(135):
        s.prepare({"messages": [{"role": "user", "content": f"prompt-{idx}"}], "reasoning_effort": "low"})
    assert len(s._prompts) == 128


def test_tool_roundtrip_and_none_excludes_schema(tok):
    from hyperburst_mistral5.parsing import StreamParser

    p = StreamParser(tok, ["weather"])
    p.feed([9, *encode(tok, "weather"), 32, *encode(tok, '{"city":"Tokyo"}'), 2], True)
    msg = p.message()
    messages = USER + [
        msg,
        {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "Sunny"},
    ]
    s = Service(None, tok=tok)
    body = verbatim(tok, s.prepare({"messages": messages, "tools": TOOLS}).prompts)
    assert "[TOOL_CALLS]weather[ARGS]" in body and "[TOOL_RESULTS]Sunny[/TOOL_RESULTS]" in body
    none = s.prepare({"messages": USER, "tools": TOOLS, "tool_choice": "none"})
    assert not none.tools and "[AVAILABLE_TOOLS]" not in verbatim(tok, none.prompts)


@pytest.mark.parametrize(
    "params",
    [
        {"reasoning_effort": "minimal"},
        {"max_tokens": 0},
        {"temperature": 2.1},
        {"top_p": 0},
        {"min_p": float("nan")},
        {"temperature": float("inf")},
        {"seed": -1},
        {"max_tokens": 5, "max_completion_tokens": 6},
        {"max_tokens": (1 << 20) - 1},
        {"n": 2},
        {"n": True},
        {"stream": "yes"},
        {"stream_options": {"include_usage": True}},
        {"parallel_tool_calls": False},
        {"tool_choice": "required"},
        {"stream_options": {"x": 2}},
        {"tools": TOOLS * 2},
        {"logprobs": True},
        {"stop": ["NO"]},
        {"model": "unknown"},
        {"messages": []},
        {"messages": [{"role": "user", "content": {"text": "bad"}}]},
        {"messages": [{"role": "user", "content": [{"type": "input_audio", "audio": "bad"}]}]},
    ],
)
def test_invalid_request(tok, params):
    with pytest.raises(BadRequest):
        Service(None, tok=tok).prepare({"messages": USER, **params})


@pytest.mark.parametrize(
    "url",
    [
        "file:///a",
        "https://example.com/image",
        "http://localhost/image",
        "data:image/png;base64,not-base64!",
        "data:image/png;base64,YWJj",
    ],
)
def test_explicit_inline_image_only(tok, url):
    with pytest.raises(BadRequest):
        Service(None, tok=tok).prepare(
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
        )


class FixtureTicket:
    def __init__(self, ids):
        self.ids = list(ids)
        self.n_collect = self.n_next = self.n_cancel = 0

    def collect(self, *, disconnect_fd):
        assert disconnect_fd == -1
        self.n_collect += 1
        return SimpleNamespace(
            tokens=self.ids, finished=True, rounds=len(self.ids), accepted=0, proposed=3 * len(self.ids)
        )

    def next(self, *, disconnect_fd):
        assert disconnect_fd == -1
        self.n_next += 1
        t = self.ids.pop(0)
        return SimpleNamespace(tokens=[t], finished=not self.ids, rounds=1, accepted=0, proposed=3)

    def cancel(self):
        self.n_cancel += 1


class FixtureEngine:
    def __init__(self, ids):
        self.ids = ids
        self.submitted = []

    def submit(self, prompt, **params):
        self.submitted.append((prompt, params))
        self.ticket = FixtureTicket(self.ids)
        return self.ticket

    def stats(self):
        return {"scheduler_closed": 0, "scheduler_fatal": 0}


def request(service, spec, path="/v1/chat/completions", method="POST", *, extra=b""):
    body = spec if isinstance(spec, bytes) else json.dumps(spec).encode()
    initial = (
        f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
    ).encode()
    handler = object.__new__(_Handler)
    handler.server = SimpleNamespace(service=service)
    handler.connection = SimpleNamespace(fileno=lambda: -1)
    handler.rfile = BytesIO(initial + extra + b"\r\n" + body)
    handler.wfile = BytesIO()
    handler.handle_one_request()
    head, output = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    code = int(head.split()[1])
    if b"text/event-stream" in head:
        events = output.decode().split("\n\n")
        assert events[-2:] == ["data: [DONE]", ""]
        return code, [json.loads(e.removeprefix("data: ")) for e in events[:-2]]
    return code, json.loads(output)


def test_http_chat_and_stream_have_identical_evidence(tok, monkeypatch):
    from hyperburst_mistral5 import parsing

    monkeypatch.setattr(parsing.secrets, "choice", lambda choices: "D")
    ids = tool_sequence(tok)[0]
    engine = FixtureEngine(ids)
    service = Service(engine, tok=tok)
    spec = {
        "messages": USER,
        "tools": TOOLS,
        "model": MODEL_ID,
        "return_token_ids": True,
        "reasoning_effort": "max",
        "seed": 44,
        "temperature": 0,
    }
    code, response = request(service, spec)
    assert code == 200 and response["object"] == "chat.completion"
    assert engine.ticket.n_collect == engine.ticket.n_cancel == 1 and engine.ticket.n_next == 0
    assert response["prompt_token_ids"] == engine.submitted[0][0]
    choice = response["choices"][0]
    assert choice["token_ids"] == ids and choice["verbatim"] == verbatim(tok, ids)
    assert choice["finish_reason"] == "tool_calls"
    assert response["usage"]["total_tokens"] == len(ids) + len(engine.submitted[0][0])
    assert response["hbm5"]["seed"] == 44 and response["hbm5"]["reasoning_effort"] == "max"
    code, events = request(service, {**spec, "stream": True, "stream_options": {"include_usage": True}})
    assert code == 200 and events[-1]["choices"] == [] and events[-1]["usage"] == response["usage"]
    assert engine.ticket.n_next == len(ids) and not engine.ticket.n_collect and engine.ticket.n_cancel == 1
    assert events[-2]["hbm5"] == response["hbm5"]
    assert events[-2]["choices"][0]["verbatim"] == choice["verbatim"]
    assert events[-2]["choices"][0]["token_ids"] == ids
    assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert reconstruct([e["choices"][0]["delta"] for e in events[:-1]]) == choice["message"]


def test_http_routes_bad_input_and_failure(tok):
    service = Service(FixtureEngine([9, 2]), tok=tok)
    code, body = request(service, b"", "/v1/models", "GET")
    assert code == 200 and body["data"][0]["id"] == MODEL_ID
    assert request(service, b"", "/health", "GET") == (200, {"status": "ok"})
    assert request(service, b"", "/stats", "GET")[0] == 200
    assert request(service, {}, "/unknown")[0] == 404
    assert request(service, {"messages": USER, "model": "no"})[0] == 404
    assert request(service, {}, extra=b"Transfer-Encoding: chunked\r\n")[0] == 400
    assert request(service, {}, extra=b"Content-Length: 2\r\n")[0] == 400
    for b in (b"{", b"null", b"[1]", b'{"seed":NaN}', b"\xff"):
        assert request(service, b)[0] == 400
    code, err = request(service, {"messages": USER})
    assert code == 500 and "error" in err and service.engine.ticket.n_cancel == 1
    code, events = request(service, {"messages": USER, "stream": True})
    assert code == 200 and "error" in events[-1] and service.engine.ticket.n_cancel == 1


def test_audit_retains_observed_ids_and_malformed_tool_output(tok):
    ids = [9, *encode(tok, "weather"), 32, *encode(tok, '{"unfinished":'), 2]
    service = Service(FixtureEngine(ids), tok=tok)
    spec = {"messages": USER, "tools": TOOLS, "return_token_ids": True}
    code, body = request(service, spec)
    assert code == 500 and "choices" not in body
    assert body["observed"] == {"token_ids": ids, "verbatim": verbatim(tok, ids), "received_final": True}
    code, streamed = request(service, {**spec, "stream": True})
    assert code == 200 and streamed[-1]["error"]["code"] == 500
    assert streamed[-1]["observed"] == body["observed"]
    early = Service(FixtureEngine([9, 2]), tok=tok)
    _, streamed = request(early, {"messages": USER, "return_token_ids": True, "stream": True})
    assert streamed[-1]["observed"] == {
        "token_ids": [9],
        "verbatim": "[TOOL_CALLS]",
        "received_final": False,
    }
