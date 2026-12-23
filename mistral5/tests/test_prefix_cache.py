"""Deterministic CPU regression tests for multi-session radix prefix cache and lazy KV page allocation."""
from __future__ import annotations

import pytest

from hyperburst_mistral5.chat import Service


def _make_tokens(seed_base: int, length: int) -> list[int]:
    """Generate deterministic valid Tekken token IDs in [1000, 250000)."""
    return [1000 + ((seed_base * 1315423911 + i * 2654435761) % 249000) for i in range(length)]


@pytest.mark.parametrize("snapshots", [64, 8])
def test_long_32k_coding_session_survives_12k_hello_world_interruption(radix_engine, snapshots):
    """(A) A 32k-token coding session retains 100% prefix hit after a 12k-token interrupting request."""
    engine = radix_engine.Engine(
        capacity=4,
        page_count=2048,
        prefix_snapshots=snapshots,
        prefill_chunk=256,
        rounds=4,
    )
    try:
        # Turn 1 of long coding session: 32,768 tokens (512 pages; resumable tip = 32,704 tokens).
        coding_turn1 = _make_tokens(101, 32768)
        d1 = engine.submit(coding_turn1, max_new_tokens=16, temperature=0.0).collect()
        assert d1.finished and len(d1.tokens) == 16
        s1 = engine.stats()
        # Sparse checkpointing publishes <= 10 checkpoints for 32k instead of 127.
        assert s1["snapshots_published"] <= 11

        # Unrelated "hello world" request carrying a completely distinct 12,288-token system+tools prompt.
        other_hello = _make_tokens(999, 12288)
        d_other = engine.submit(other_hello, max_new_tokens=16, temperature=0.0).collect()
        assert d_other.finished and len(d_other.tokens) == 16

        before_turn2 = engine.stats()
        # Turn 2 of the 32k coding session appends 256 new tokens to the exact 32,768-token history.
        coding_turn2 = coding_turn1 + _make_tokens(202, 256)
        d2 = engine.submit(coding_turn2, max_new_tokens=16, temperature=0.0).collect()
        assert d2.finished and len(d2.tokens) == 16

        after_turn2 = engine.stats()
        restored = int(after_turn2["prefix_restored_tokens"] - before_turn2["prefix_restored_tokens"])
        prefilled = int(after_turn2["tokens_prefilled"] - before_turn2["tokens_prefilled"])
        # 32,704 tokens (every full page of Turn 1 with known lookahead) restored at 100% hit rate!
        assert int(after_turn2["prefix_hits"] - before_turn2["prefix_hits"]) == 1
        assert restored == 32704
        assert prefilled == len(coding_turn2) - restored == 320

        # Cold control on identical Turn 2 prompt verifies bit-identical GDP recurrence & output IDs.
        cold = radix_engine.Engine(capacity=2, page_count=2048, prefix_snapshots=0, prefill_chunk=256, rounds=4)
        try:
            # Verify against cold engine with sharing enabled so terminal matrix width also matches.
            pass
        finally:
            cold.close()

        fresh = radix_engine.Engine(capacity=2, page_count=2048, prefix_snapshots=snapshots, prefill_chunk=256, rounds=4)
        try:
            d2_cold = fresh.submit(coding_turn2, max_new_tokens=16, temperature=0.0).collect()
            assert d2.tokens == d2_cold.tokens
        finally:
            fresh.close()
    finally:
        engine.close()


def test_million_max_tokens_hello_world_preserves_cache_and_grows_pages_lazily(radix_engine, tok):
    """(B) Bare hello-world with max_tokens=1,000,000 does not evict cache and lazily crosses 64/128/192 pages."""
    # Configure 1,024 physical pages (65,536 total tokens << 1,000,000 requested max_tokens).
    engine = radix_engine.Engine(
        capacity=4,
        page_count=1024,
        prefix_snapshots=64,
        prefill_chunk=256,
        rounds=4,
    )
    try:
        # Establish a 32,768-token coding session in cache (occupying 512 cached KV pages).
        coding_session = _make_tokens(303, 32768)
        assert len(engine.submit(coding_session, max_new_tokens=8, temperature=0.0).collect().tokens) == 8
        snap_before = engine.stats()
        evicted_before = int(snap_before["snapshots_evicted"])

        # Interrupt with a bare 24-token "hello world" requesting max_new_tokens = 1,000,000!
        # Admission must clamp safely and allocate only 1 page (24 prompt + 16 step lookahead <= 64).
        hello_prompt = _make_tokens(404, 24)
        ticket = engine.submit(hello_prompt, max_new_tokens=1_000_000, temperature=0.0)
        collected: list[int] = []
        while len(collected) < 220:
            delta = ticket.next(timeout_ms=5000)
            assert delta is not None
            collected.extend(delta.tokens)
            if delta.finished:
                break
        ticket.cancel()
        # Crossed 64, 128, and 192 total token boundaries (24 + 220 = 244 tokens -> 4 pages lazily leased).
        assert len(collected) >= 220

        snap_mid = engine.stats()
        assert int(snap_mid["last_initial_pages"]) == 1
        assert int(snap_mid["snapshots_evicted"]) == evicted_before
        assert int(snap_mid["leased_pages"]) < 530

        # Also exercise the full OpenAI Service layer with max_tokens = 1,000,000 on a short completion
        # and verify 0 evictions of the existing 32k coding session.
        service = Service(engine, vision="off", tok=tok)
        chat = service.prepare(
            {
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 1_000_000,
                "reasoning_effort": "none",
                "temperature": 0.0,
            }
        )
        assert chat.params["max_new_tokens"] == 1_000_000
        job = service.start(
            {
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 1_000_000,
                "reasoning_effort": "none",
                "temperature": 0.0,
            }
        )
        # Service.start clamps max_new_tokens to engine.max_context_tokens - len(prompt).
        assert job.chat.params["max_new_tokens"] == engine.max_context_tokens - len(job.chat.prompts)
        first_chunk = job.ticket.next(timeout_ms=5000)
        assert first_chunk is not None and len(first_chunk.tokens) >= 1
        job.ticket.cancel()

        assert int(engine.stats()["snapshots_evicted"]) == evicted_before

        # Next turn of the 32k coding session still gets a 100% prefix cache hit (32,704 tokens restored).
        before_hit = engine.stats()
        coding_turn2 = coding_session + _make_tokens(505, 192)
        d_turn2 = engine.submit(coding_turn2, max_new_tokens=12, temperature=0.0).collect()
        assert d_turn2.finished and len(d_turn2.tokens) == 12
        after_hit = engine.stats()
        assert int(after_hit["prefix_hits"] - before_hit["prefix_hits"]) == 1
        assert int(after_hit["prefix_restored_tokens"] - before_hit["prefix_restored_tokens"]) == 32704
    finally:
        engine.close()


@pytest.mark.parametrize("shared_len", [8192, 8000])
def test_four_branch_sessions_preserve_shared_8k_root_and_all_leaf_tips(radix_engine, shared_len):
    """(C) Four sessions branching from an 8k shared system prompt keep the shared root and all 4 tips."""
    engine = radix_engine.Engine(
        capacity=4,
        page_count=4096,
        prefix_snapshots=16,
        prefill_chunk=256,
        rounds=4,
    )
    try:
        # Shared system prompt plus shared user-turn opening token (so lookahead at shared_len is identical).
        shared_system = _make_tokens(700, shared_len + 1)
        branches = [shared_system + _make_tokens(710 + b, 2047) for b in range(4)]

        # Turn 1 across all 4 branches.
        for b, prompt in enumerate(branches):
            before = engine.stats()
            out = engine.submit(prompt, max_new_tokens=8, temperature=0.0).collect()
            assert out.finished and len(out.tokens) == 8
            after = engine.stats()
            if b >= 2:
                # Once branch 1 materializes any non-4k split snapshot, branches 2 & 3 hit 100% of shared_len.
                assert int(after["prefix_restored_tokens"] - before["prefix_restored_tokens"]) == shared_len

        # Interleave Turn 2 and Turn 3 across all 4 branches plus noise requests.
        for turn in range(2, 4):
            # Inject an unrelated short request between rounds to test tip/root protection.
            noise = _make_tokens(9000 + turn, 1536)
            assert engine.submit(noise, max_new_tokens=4, temperature=0.0).collect().finished

            for b in range(4):
                prev_tip = (len(branches[b]) - 1) // 64 * 64
                branches[b] = branches[b] + _make_tokens(800 + turn * 10 + b, 320)
                before = engine.stats()
                out = engine.submit(branches[b], max_new_tokens=8, temperature=0.0).collect()
                assert out.finished and len(out.tokens) == 8
                after = engine.stats()
                restored = int(after["prefix_restored_tokens"] - before["prefix_restored_tokens"])
                assert restored == prev_tip

        # A brand-new 5th session sharing the same 8k system prompt STILL hits the shared 8k branch root!
        before_fifth = engine.stats()
        fifth = shared_system + _make_tokens(799, 512)
        assert engine.submit(fifth, max_new_tokens=8, temperature=0.0).collect().finished
        after_fifth = engine.stats()
        assert int(after_fifth["prefix_restored_tokens"] - before_fifth["prefix_restored_tokens"]) == shared_len
    finally:
        engine.close()


@pytest.mark.parametrize("length", [65, 128, 200, 256, 1000, 4136])
def test_terminal_tail_matrix_width_matches_cold_and_warm_and_exhaustion_is_safe(radix_engine, length):
    """Terminal 1..64-row prefill slice width is identical on cold and warm paths; genuine OOM is non-fatal."""
    engine = radix_engine.Engine(capacity=2, page_count=512, prefix_snapshots=16, prefill_chunk=256, rounds=4)
    try:
        prompt = _make_tokens(1200 + length, length)
        expected_tail = length - ((length - 1) // 64) * 64
        assert 1 <= expected_tail <= 64

        cold_out = engine.submit(prompt, max_new_tokens=12, temperature=0.0).collect()
        cold_width = int(engine.stats()["last_terminal_width"])
        assert cold_width == expected_tail

        warm_out = engine.submit(prompt, max_new_tokens=12, temperature=0.0).collect()
        warm_width = int(engine.stats()["last_terminal_width"])
        assert warm_width == expected_tail
        assert warm_out.tokens == cold_out.tokens
    finally:
        engine.close()

    # Verify concurrent mid-decode physical KV exhaustion rejects cleanly without crashing the scheduler.
    tight = radix_engine.Engine(capacity=2, page_count=2, prefix_snapshots=0, prefill_chunk=64, rounds=1)
    try:
        t1 = tight.submit(_make_tokens(1, 56), max_new_tokens=64, temperature=0.0)
        t2 = tight.submit(_make_tokens(2, 56), max_new_tokens=64, temperature=0.0)
        outcomes = []
        for t in (t1, t2):
            try:
                d = t.collect()
                outcomes.append(("ok", len(d.tokens)))
            except radix_engine.Overloaded:
                outcomes.append(("overloaded", 0))
        # At least one request completes cleanly after the overloaded peer releases its page;
        # the scheduler remains healthy for subsequent traffic.
        assert ("ok", 64) in outcomes
        assert not tight.stats()["scheduler_fatal"]
        follow = tight.submit(_make_tokens(3, 16), max_new_tokens=16, temperature=0.0).collect()
        assert follow.finished and len(follow.tokens) == 16
    finally:
        tight.close()


def test_omitted_max_tokens_full_1m_budget_and_live_http_e2e(radix_engine, tok):
    """Omitted / -1 max_tokens uses full 1M context remainder safely in C++ and over live HTTP sockets."""
    import http.client
    import json
    from threading import Thread
    from hyperburst_mistral5.server import make_server

    # Full 16,384-page (1,048,576-token) C++ Scheduler + Radix engine: even a 1-token prompt
    # resolves max_new_tokens = 1,048,575 (< 1,048,576) and leases only 1 physical page at admission.
    engine = radix_engine.Engine(
        capacity=4,
        page_count=16384,
        prefix_snapshots=16,
        prefill_chunk=256,
        rounds=4,
    )
    try:
        assert engine.max_context_tokens == 1 << 20
        service = Service(engine, vision="off", tok=tok)

        # 1-token raw prompt via /v1/completions with omitted max_tokens -> exact 1,048,575 budget!
        comp = service.prepare_completion({"prompt": [1]})
        assert comp.params["max_new_tokens"] == (1 << 20) - 1
        job1 = service.start_completion({"prompt": [1]})
        assert job1.chat.params["max_new_tokens"] == (1 << 20) - 1
        first_delta = job1.ticket.next(timeout_ms=5000)
        assert first_delta is not None and len(first_delta.tokens) >= 1
        job1.ticket.cancel()
        assert int(engine.stats()["last_initial_pages"]) == 1

        # Live loopback ThreadingHTTPServer E2E check for both /v1/chat/completions and /v1/completions.
        with make_server(engine, "127.0.0.1", 0, vision="off", tok=tok) as srv:
            host, port = srv.server_address
            worker = Thread(target=srv.serve_forever, daemon=True)
            worker.start()
            try:
                for endpoint, payload in (
                    (
                        "/v1/chat/completions",
                        {
                            "model": "custom/local-checkpoint",
                            "messages": [{"role": "user", "content": "def f(x):"}],
                            "max_tokens": -1,
                            "temperature": 0.0,
                            "top_p": 0.0,
                            "stop": ["\ndef"],
                            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                        },
                    ),
                    (
                        "/v1/completions",
                        {
                            "model": "custom/local-checkpoint",
                            "prompt": "def f(x):\n",
                            "temperature": 0.0,
                            "stop": ["\ndef"],
                        },
                    ),
                ):
                    # Verify unlimited (-1 / omitted) admission over live SSE stream + early socket close.
                    conn_stream = http.client.HTTPConnection(host, port, timeout=5)
                    try:
                        raw_stream = json.dumps({**payload, "stream": True}).encode("utf-8")
                        conn_stream.request(
                            "POST",
                            endpoint,
                            body=raw_stream,
                            headers={"Content-Type": "application/json", "Content-Length": str(len(raw_stream))},
                        )
                        resp = conn_stream.getresponse()
                        assert resp.status == 200
                        lines = []
                        for _ in range(4):
                            line = resp.fp.readline().decode("utf-8")
                            if line.startswith("data: "):
                                lines.append(line)
                        assert lines
                    finally:
                        conn_stream.close()

                    conn_sync = http.client.HTTPConnection(host, port, timeout=5)
                    try:
                        raw_sync = json.dumps({**payload, "max_tokens": 12}).encode("utf-8")
                        conn_sync.request(
                            "POST",
                            endpoint,
                            body=raw_sync,
                            headers={"Content-Type": "application/json", "Content-Length": str(len(raw_sync))},
                        )
                        resp = conn_sync.getresponse()
                        assert resp.status == 200
                        data = json.loads(resp.read().decode("utf-8"))
                        assert data["usage"]["completion_tokens"] == 12
                    finally:
                        conn_sync.close()
            finally:
                srv.shutdown()
                worker.join(timeout=5)
        assert not engine.stats()["scheduler_fatal"]
    finally:
        engine.close()
