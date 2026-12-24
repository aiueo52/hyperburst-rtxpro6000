"""Incremental Tekken v15 stream parser and server CLI overlay resolution tests."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hyperburst_mistral5 import server
from hyperburst_mistral5.model_config import verbatim
from hyperburst_mistral5.parsing import InvalidOutput, StreamParser


def encode(tok, text: str) -> list[int]:
    return tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False)


def reconstruct(events):
    content, reasoning, calls = "", "", []
    for event in events:
        content += event.get("content", "")
        if "reasoning" in event or "reasoning_content" in event:
            assert event.get("reasoning") == event.get("reasoning_content")
        reasoning += event.get("reasoning_content", "")
        for part in event.get("tool_calls", []):
            i = part["index"]
            if "id" in part:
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
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message


def test_all_token_boundaries_parallel_calls_and_escaped_json(tok):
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
    for split in range(len(seq)):
        parser = StreamParser(tok, ["weather"])
        parts = parser.feed(seq[:split], False) + parser.feed(seq[split:], True)
        message = parser.message()
        assert parser.finish_reason == "tool_calls"
        assert reconstruct(parts) == message
        assert message["content"] is None
        assert message["reasoning"] == "Context 🦊  抜粋"
        assert [t["function"]["name"] for t in message["tool_calls"]] == ["weather", "weather"]
        assert [c["function"]["arguments"] for c in message["tool_calls"]] == [raw, '{"city":"Paris"}']


def test_ordinary_text_never_acts_as_a_control_token(tok):
    text = "Literal [THINK]🦊[/THINK] [TOOL_CALLS]weather[ARGS]{}  \n"
    ids = encode(tok, text)
    p = StreamParser(tok)
    events = [e for token in ids for e in p.feed([token], False)]
    events.extend(p.feed([2], True))
    assert p.message() == reconstruct(events) == {"role": "assistant", "content": text}
    with pytest.raises(InvalidOutput):
        p.feed([2], True)


def test_unicode_byte_fallback_across_every_delta(tok):
    tk = tok.instruct_tokenizer.tokenizer
    text = "𐍈やら🐈‍⬛한글🌦"
    ids = [tk.num_special_tokens + b for b in text.encode("utf-8")]
    assert verbatim(tok, ids) == text
    p = StreamParser(tok)
    events = [e for token in [34, *ids, 35, *ids] for e in p.feed([token], False)]
    events.extend(p.feed([2], True))
    assert p.message() == reconstruct(events) == {
        "role": "assistant",
        "content": text,
        "reasoning": text,
        "reasoning_content": text,
    }


def test_stop_holdback_ignores_thinking_and_matches_every_split(tok):
    from hyperburst_mistral5.parsing import TextStreamParser

    stops = ["\nclass", "\ndef", "\n#", "\nif", "\nprint", "```"]
    thought = "Plan:\ndef helper(x):\n    return x\n```python\npass\n```\n"
    answer_before = "def add(a, b):\n    return a + b\n"
    answer_after = "\ndef next_example():\n    print(99)\n"
    seq = [34, *encode(tok, thought), 35, *encode(tok, answer_before + answer_after), 9, 2]

    # Single-shot and every two-way / single-token split must emit identical visible content
    # without ever triggering on \ndef or ``` inside [THINK]..[/THINK] or leaking the stop string.
    for split in range(1, len(seq)):
        p = StreamParser(tok, stop=stops)
        parts = p.feed(seq[:split], False)
        if p.finish_reason is None:
            parts.extend(p.feed(seq[split:], True))
        msg = p.message()
        assert p.finish_reason == "stop"
        assert msg["reasoning"] == msg["reasoning_content"] == thought.rstrip()
        assert msg["content"] == answer_before
        assert reconstruct(parts) == msg

    # Token-by-token streaming never leaks a single character of any stop prefix past the cut.
    p_tok = StreamParser(tok, stop=stops)
    streamed = []
    for t in seq:
        streamed.extend(p_tok.feed([t], t == 2))
        if p_tok.finish_reason is not None:
            break
    assert p_tok.finish_reason == "stop"
    assert reconstruct(streamed)["content"] == answer_before

    # Overlapping prefix holdback ("abcdef" vs "bc") must agree across all chunk boundaries.
    for body, expected in (("0123abcdef99", "0123"), ("0123abczzz", "0123a"), ("0123abc", "0123a")):
        raw_ids = [*encode(tok, body), 2]
        for split in range(1, len(raw_ids)):
            tp = TextStreamParser(tok, stop=["abcdef", "bc"])
            emitted = "".join(tp.feed(raw_ids[:split], False))
            if tp.finish_reason is None:
                emitted += "".join(tp.feed(raw_ids[split:], True))
            assert tp.finish_reason == "stop"
            assert emitted == tp.text() == expected

    # Leading formatting newlines immediately after [/THINK] must not prematurely trigger
    # "\n```" or "\ndef" before the first visible character of the answer across any split.
    fenced_body = "\n\n```python\ndef solve(x):\n    return x + 1"
    fenced_seq = [34, *encode(tok, "plan"), 35, *encode(tok, fenced_body + "\n```\nextra"), 2]
    for split in range(1, len(fenced_seq)):
        pf = StreamParser(tok, stop=["\n```", "\nclass"])
        out_f = pf.feed(fenced_seq[:split], False)
        if pf.finish_reason is None:
            out_f.extend(pf.feed(fenced_seq[split:], True))
        assert pf.finish_reason == "stop"
        assert pf.message()["content"] == fenced_body
        assert reconstruct(out_f) == pf.message()

    unfenced_body = "\n\ndef solve(x):\n    return x + 1"
    unfenced_seq = [34, *encode(tok, "plan"), 35, *encode(tok, unfenced_body + "\ndef extra():\n    return 0"), 2]
    for split in range(1, len(unfenced_seq)):
        pu = StreamParser(tok, stop=["\ndef", "\n```"])
        out_u = pu.feed(unfenced_seq[:split], False)
        if pu.finish_reason is None:
            out_u.extend(pu.feed(unfenced_seq[split:], True))
        assert pu.finish_reason == "stop"
        assert pu.message()["content"] == unfenced_body
        assert reconstruct(out_u) == pu.message()


def test_think_watch_detects_single_token_phrase_and_rumination_loops(tok):
    # 1. Consecutive single-token stall (>= 32 identical tokens inside [THINK]).
    p_run = StreamParser(tok, watch_thinking=True)
    p_run.feed([34] + [1065] * 31, False)
    assert not p_run.think_looped
    p_run.feed([1065], False)
    assert p_run.think_looped

    # 2. Repeated 32-token phrase (>= 4 times), while prompt-quoted 32-grams allow up to 5 separated quotes.
    phrase = list(range(1040, 1072))
    p_ng = StreamParser(tok, watch_thinking=True)
    p_ng.feed([34] + phrase * 3, False)
    assert not p_ng.think_looped
    p_ng.feed(phrase, False)
    assert p_ng.think_looped

    p_quoted = StreamParser(tok, watch_thinking=True, prompt_ids=[1] + phrase)
    for sep in (2001, 2002, 2003, 2004, 2005):
        p_quoted.feed([34 if sep == 2001 else sep, *phrase], False)
    assert not p_quoted.think_looped
    p_quoted.feed([2006, *phrase], False)
    assert p_quoted.think_looped

    # 3. Closing [/THINK] resets the loop watch cleanly.
    p_quoted.feed([35, *encode(tok, "done"), 2], True)
    assert not p_quoted.think_looped and p_quoted.finish_reason == "stop"


def test_unclosed_and_repeated_think_markers(tok):
    p = StreamParser(tok, ["weather"])
    p.feed([35, 34, 34, *encode(tok, "推論"), 9, *encode(tok, "weather"), 32, *encode(tok, "{}"), 2], True)
    assert p.message()["reasoning"] == "推論" and p.finish_reason == "tool_calls"
    p = StreamParser(tok)
    p.feed([34, *encode(tok, "partial")], True)
    assert p.message()["reasoning"] == "partial" and p.finish_reason == "length"


def test_generation_errors_and_truncation_are_distinct(tok):
    name = encode(tok, "weather")
    for seq in (
        [9, 2],
        [9, *name, 32, *encode(tok, "[]"), 2],
        [9, *name, 32, *encode(tok, '{"x":NaN}'), 2],
        [9, *name, 32, *encode(tok, '{"city":'), 2],
        [32, 2],
        [2, 5],
        [9, *name, 9, 2],
        [9, *encode(tok, "undeclared"), 32, 2],
    ):
        with pytest.raises(InvalidOutput):
            StreamParser(tok, ["weather"]).feed(seq, True)
    truncated = StreamParser(tok, ["weather"])
    truncated.feed([9, *name, 32, *encode(tok, '{"city":')], True)
    assert truncated.finish_reason == "length"
    assert truncated.message()["tool_calls"][0]["function"]["arguments"] == '{"city":'


def test_cli_overlay_resolution_and_modes(tmp_path: Path, monkeypatch):
    overlays = tmp_path / "overlays"
    mtp = overlays / "mtp_dual_d8"
    loop = overlays / "hyperloop"
    mtp.mkdir(parents=True)
    loop.mkdir(parents=True)
    (mtp / "m5_d8_step_adapters.safetensors").write_bytes(b"placeholder")
    (mtp / "manifest.json").write_text("{}\n")
    (loop / "manifest.json").write_text("{}\n")
    model_root = tmp_path / "model"
    model_root.mkdir()

    monkeypatch.delenv("HBM5_MODEL_PATH", raising=False)
    monkeypatch.delenv("HBM5_OVERLAY_DIR", raising=False)

    cli = server.build_parser()
    # 1. hyperloop mode automatically resolves both mtp_dual_d8 and hyperloop.
    args, kw = server.resolve_engine_kwargs(
        cli,
        cli.parse_args(["--mode", "hyperloop", "--model-path", str(model_root), "--overlay-dir", str(overlays)]),
    )
    assert os.environ["HBM5_MODEL_PATH"] == str(model_root)
    assert args.precision == "hyper"
    assert kw["loop_steps"] == 2
    assert kw["loop_overlay"] == str(loop)
    assert kw["drafter_overlay"] == str(mtp)
    assert kw["drafter_topology"] == "span_hybrid"
    assert kw["spec_mode"] == "tree8"
    assert kw["draft_fp4"] is True
    assert kw["draft_min_depth"] == 5
    assert kw["draft_min_gap"] == 1.0
    assert kw["draft_think_gap"] == 1.25

    # 2. single-pass hyper resolves mtp_dual_d8 without loop_overlay.
    args2, kw2 = server.resolve_engine_kwargs(
        cli,
        cli.parse_args(["--precision", "hyper", "--hyper-l2-mib", "64", "--overlay-dir", str(overlays)]),
    )
    assert "loop_overlay" not in kw2 and "loop_steps" not in kw2
    assert kw2["drafter_overlay"] == str(mtp)
    assert kw2["drafter_topology"] == "span_hybrid"
    assert kw2["draft_think_gap"] == 1.5
    assert kw2["hyper_l2_mib"] == 64

    # 3. explicit --verifier tree16 with hyper/hyperloop automatically resolves mtp_dual_d8 + span_hybrid.
    args_t16, kw_t16 = server.resolve_engine_kwargs(
        cli,
        cli.parse_args(["--mode", "hyperloop", "--verifier", "tree16", "--overlay-dir", str(overlays)]),
    )
    assert args_t16.spec_mode == "tree16"
    assert kw_t16["drafter_overlay"] == str(mtp)
    assert kw_t16["drafter_topology"] == "span_hybrid"
    assert kw_t16["draft_fp4"] is True
    assert kw_t16["loop_overlay"] == str(loop)

    # 3b. --mode hyperloop with missing hyperloop/manifest.json fails fast unless --loop-overlay none is passed.
    missing_loop = tmp_path / "overlays_no_bridge"
    (missing_loop / "mtp_dual_d8").mkdir(parents=True)
    (missing_loop / "mtp_dual_d8" / "m5_d8_step_adapters.safetensors").write_bytes(b"placeholder")
    with pytest.raises(SystemExit) as exc_missing:
        server.resolve_engine_kwargs(cli, cli.parse_args(["--mode", "hyperloop", "--overlay-dir", str(missing_loop)]))
    assert exc_missing.value.code == 2
    _, kw_ident = server.resolve_engine_kwargs(
        cli,
        cli.parse_args(["--mode", "hyperloop", "--loop-overlay", "none", "--overlay-dir", str(missing_loop)]),
    )
    assert "loop_overlay" not in kw_ident and kw_ident["loop_steps"] == 2

    # 4. normal mode defaults to stock linear3 without external overlays.
    args3, kw3 = server.resolve_engine_kwargs(cli, cli.parse_args(["--precision", "normal"]))
    assert args3.precision == "normal"
    assert kw3["spec_mode"] == "linear3"
    assert not any(k.startswith(("drafter_", "loop_", "submoe_")) for k in kw3)

    # 4. Invalid combinations are rejected cleanly with exit code 2.
    for bad in (
        ["--mode", "hyperloop", "--loop-steps", "1"],
        ["--precision", "normal", "--submoe-k-root", "6"],
        ["--precision", "normal", "--hyper-l2-mib", "64"],
        ["--spec-mode", "tree8", "--tree-width", "4"],
        ["--host", "0.0.0.0"],
        ["--answer-room", "-1"],
        ["--answer-room", "invalid"],
    ):
        with pytest.raises(SystemExit) as exc:
            server.resolve_engine_kwargs(cli, cli.parse_args(bad))
        assert exc.value.code == 2

    args_ar, _ = server.resolve_engine_kwargs(cli, cli.parse_args(["--precision", "normal", "--answer-room", "512"]))
    assert args_ar.answer_room == 512
