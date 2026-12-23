"""Preventive hardening regression tests for parsing, serving, CLI, build, and C++ scheduler/radix."""
from __future__ import annotations

from io import BytesIO
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import sysconfig
from threading import Thread
from types import SimpleNamespace

import pytest

from hyperburst_mistral5 import server
from hyperburst_mistral5.chat import BadRequest, MODEL_ID, Service, _check_messages
from hyperburst_mistral5.parsing import StreamParser


def _encode(tok, text: str) -> list[int]:
    return tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False)


def test_stream_parser_skip_special_tokens_toggled(tok):
    ids = [34, *_encode(tok, "plan"), 35, 14, *_encode(tok, "hello"), 16, 2]
    p_skip = StreamParser(tok, skip_special_tokens=True)
    p_skip.feed(ids, True)
    msg_skip = p_skip.message()
    assert msg_skip["reasoning"] == "plan"
    assert msg_skip["content"] == "hello"

    p_keep = StreamParser(tok, skip_special_tokens=False)
    p_keep.feed(ids, True)
    msg_keep = p_keep.message()
    assert "[AVAILABLE_TOOLS]" in msg_keep["content"]
    assert "[TOOL_RESULTS]" in msg_keep["content"]

    from tests.test_chat import FixtureEngine

    svc = Service(FixtureEngine(ids), tok=tok)
    comp = svc.start({"messages": [{"role": "user", "content": "hi"}]})
    assert comp.result(-1)["choices"][0]["message"]["content"] == "hello"

    svc_keep = Service(FixtureEngine(ids), tok=tok)
    comp_keep = svc_keep.start({"messages": [{"role": "user", "content": "hi"}], "skip_special_tokens": False})
    assert "[AVAILABLE_TOOLS]" in comp_keep.result(-1)["choices"][0]["message"]["content"]


def test_openai_compat_rejects_unsupported_penalties_and_handles_thinking_parts(tok, monkeypatch):
    svc = Service(None, tok=tok)
    user = [{"role": "user", "content": "hi"}]
    for bad in (
        {"frequency_penalty": 0.5},
        {"presence_penalty": -0.5},
        {"repetition_penalty": 1.1},
        {"logit_bias": {"100": 1.0}},
        {"stream": True, "stream_options": {"continuous_usage_stats": True}},
    ):
        with pytest.raises(BadRequest):
            svc.prepare({"messages": user, **bad})

    ok_stream = svc.prepare({"messages": user, "stream": True, "stream_options": {"include_usage": None}})
    assert ok_stream.include_usage is False

    # Assistant thinking content blocks pass _check_messages validation.
    assert _check_messages([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "step"}, {"type": "text", "text": "ans"}]},
        {"role": "user", "content": "next"},
    ]) == 0

    # Pixtral ValueError converts cleanly to BadRequest (HTTP 400).
    from tests.conftest import inline_png

    class BadTower:
        def project(self, ids, images):
            raise ValueError("mismatched image token grid")

    svc_vis = Service(None, vision="cpu", tok=tok)
    svc_vis._tower = BadTower()
    with pytest.raises(BadRequest, match="mismatched image token grid"):
        svc_vis.prepare({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": inline_png(28, 28)}}]}]})


def test_server_sse_cancelled_overloaded_shutdown_and_503_fastpath(tok, monkeypatch):
    class Cancelled(RuntimeError):
        pass

    class Overloaded(RuntimeError):
        pass

    class StubTicket:
        def __init__(self, exc):
            self.exc = exc
            self.cancelled = False

        def next(self, *, disconnect_fd):
            raise self.exc

        def cancel(self):
            self.cancelled = True

    class StubEngine:
        def __init__(self, exc):
            self.exc = exc

        def submit(self, prompt, **params):
            return StubTicket(self.exc)

    def run_stream(exc):
        svc = Service(StubEngine(exc), tok=tok)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        raw = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        handler = object.__new__(server._Handler)
        handler.server = SimpleNamespace(service=svc)
        handler.connection = SimpleNamespace(fileno=lambda: -1)
        handler.rfile = BytesIO(raw)
        handler.wfile = BytesIO()
        handler.handle_one_request()
        return handler.wfile.getvalue()

    cancelled_bytes = run_stream(Cancelled("client closed"))
    assert b"native stream failed" not in cancelled_bytes
    assert b"data: [DONE]" not in cancelled_bytes

    overloaded_bytes = run_stream(Overloaded("pool busy"))
    assert b"rate_limit_error" in overloaded_bytes
    assert b"data: [DONE]" in overloaded_bytes

    # Shutdown order: engine.close() must run BEFORE server.server_close().
    order: list[str] = []

    class DummyEngine:
        def close(self):
            order.append("engine.close")

    class DummyServer:
        server_address = ("127.0.0.1", 8123)
        service = SimpleNamespace(engine=DummyEngine())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            order.append("server_close")

        def serve_forever(self):
            order.append("serve_forever")

    monkeypatch.setattr(server, "preflight", lambda cli, args, kw: tok)
    monkeypatch.setattr(server, "make_server", lambda eng, h, p, vision, tok=None: DummyServer())
    monkeypatch.setitem(sys.modules, "libhyperburst_mistral5_sm120", SimpleNamespace(Engine=lambda **kw: DummyEngine()))
    server.main(["--precision", "normal", "--port", "0"])
    assert order == ["serve_forever", "engine.close", "server_close"]

    # 503 overload fast-path applies timeout and swallows disconnect errors.
    srv_obj = object.__new__(server._Server)
    srv_obj._clients = SimpleNamespace(acquire=lambda blocking=False: False)
    shut_down = []
    srv_obj.shutdown_request = lambda req: shut_down.append(req)
    timeouts = []

    class FailingSocket:
        def settimeout(self, t):
            timeouts.append(t)

        def sendall(self, data):
            raise BrokenPipeError("gone")

    sock = FailingSocket()
    srv_obj.process_request(sock, ("127.0.0.1", 12345))
    assert timeouts == [2.0] and shut_down == [sock]
    assert server.MAX_BODY == 64 << 20


def test_cli_help_without_mistral_common_and_error_clarity(tmp_path: Path, capsys):
    # --help works even when mistral_common cannot be imported.
    py_root = Path(__file__).resolve().parents[1] / "python"
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.meta_path.insert(0, type('B', (), {'find_spec': lambda s, n, *a: (_ for _ in ()).throw(ModuleNotFoundError(n)) if n.startswith('mistral_common') else None})()); "
            "from hyperburst_mistral5 import server; server.main(['--help'])",
        ],
        env={**os.environ, "PYTHONPATH": str(py_root), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "--mode" in res.stdout

    overlays = tmp_path / "overlays"
    mtp = overlays / "mtp_dual_d8"
    mtp.mkdir(parents=True)
    (mtp / "m5_d8_step_adapters.safetensors").write_bytes(b"ok")

    cli = server.build_parser()
    # --precision hyper --verifier linear8 resolves mtp_dual_d8 automatically in chain topology.
    _, kw_lin8 = server.resolve_engine_kwargs(
        cli, cli.parse_args(["--precision", "hyper", "--verifier", "linear8", "--overlay-dir", str(overlays)]),
    )
    assert kw_lin8["spec_mode"] == "linear8"
    assert kw_lin8["drafter_overlay"] == str(mtp)
    assert kw_lin8["drafter_topology"] == "chain"

    # Passing identical --drafter-overlay DIR and --drafter-path DIR is accepted; distinct fails.
    _, kw_same = server.resolve_engine_kwargs(
        cli, cli.parse_args(["--precision", "normal", "--drafter-overlay", str(mtp), "--drafter-path", str(mtp)]),
    )
    assert kw_same["drafter_overlay"] == str(mtp)

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    with pytest.raises(SystemExit):
        server.resolve_engine_kwargs(
            cli, cli.parse_args(["--precision", "normal", "--drafter-overlay", str(mtp), "--drafter-path", str(other_dir)]),
        )

    # Clear errors for missing mtp_dual_d8, custom missing --loop-overlay, and numeric bounds.
    empty_ov = tmp_path / "empty_ov"
    empty_ov.mkdir()
    with pytest.raises(SystemExit):
        server.resolve_engine_kwargs(cli, cli.parse_args(["--precision", "hyper", "--overlay-dir", str(empty_ov)]))
    err = capsys.readouterr().err
    assert "m5_d8_step_adapters.safetensors" in err and "--drafter-overlay stock" in err

    missing_loop = tmp_path / "no_such_loop"
    with pytest.raises(SystemExit):
        server.resolve_engine_kwargs(
            cli, cli.parse_args(["--mode", "hyperloop", "--loop-overlay", str(missing_loop)]),
        )
    assert str(missing_loop / "manifest.json") in capsys.readouterr().err

    for bad in (
        ["--capacity", "65"],
        ["--rounds", "0"],
        ["--prefill-chunk", "65"],
        ["--submoe-mass", "nan"],
        ["--port", "70000"],
    ):
        with pytest.raises(SystemExit):
            server.resolve_engine_kwargs(cli, cli.parse_args(bad))


def test_build_sm120_conda_stubs_shlex_and_fallback(tmp_path: Path, monkeypatch):
    mistral5_root = Path(__file__).resolve().parents[1]
    if str(mistral5_root) not in sys.path:
        sys.path.insert(0, str(mistral5_root))
    import build_sm120

    # Conda CUDA layout + stubs check.
    conda_cuda = tmp_path / "conda_cuda"
    inc = conda_cuda / "targets" / "x86_64-linux" / "include"
    lib = conda_cuda / "targets" / "x86_64-linux" / "lib"
    (lib / "stubs").mkdir(parents=True)
    inc.mkdir(parents=True)
    (inc / "cuda_runtime_api.h").write_text("// stub\n")
    (lib / "libcudart.so").write_text("")
    (lib / "stubs" / "libcuda.so").write_text("")
    got_inc, got_lib = build_sm120.resolve_cuda_paths(conda_cuda)
    assert got_inc == inc and got_lib == lib

    # Stale CUDA_HOME (CUDA 12.x) skips to valid CUDA 13.0 nvcc on PATH.
    cu12 = tmp_path / "cuda12"
    cu13 = tmp_path / "cuda13"
    (cu12 / "bin").mkdir(parents=True)
    (cu13 / "bin").mkdir(parents=True)
    nv12 = cu12 / "bin" / "nvcc"
    nv13 = cu13 / "bin" / "nvcc"
    nv12.write_text("#!/bin/sh\n")
    nv13.write_text("#!/bin/sh\n")
    nv12.chmod(0o755)
    nv13.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(cu12))
    monkeypatch.setattr(build_sm120.shutil, "which", lambda cmd: str(nv13) if cmd == "nvcc" else "/usr/bin/" + cmd)

    def fake_verify(home: Path) -> str:
        if home == cu12:
            raise RuntimeError("CUDA 12 unsupported")
        return "Cuda compilation tools, release 13.0"

    monkeypatch.setattr(build_sm120, "verify_nvcc_sm120a", fake_verify)
    assert build_sm120.detect_cuda_home() == cu13

    # Verify MAX_JOBS="", CXX="ccache g++" shlex.split, stubs -L, -ccbin, EXT_SUFFIX in build_sm120.main().
    recorded_cmds: list[list[str]] = []
    fake_lib = cu13 / "lib64"
    (fake_lib / "stubs").mkdir(parents=True)
    (cu13 / "include").mkdir()
    (cu13 / "include" / "cuda_runtime_api.h").write_text("// ok\n")
    (fake_lib / "libcudart.so").write_text("")
    (fake_lib / "stubs" / "libcuda.so").write_text("")
    fake_py_inc = tmp_path / "py_inc"
    fake_py_inc.mkdir()
    (fake_py_inc / "Python.h").write_text("// ok\n")

    monkeypatch.setenv("MAX_JOBS", "")
    monkeypatch.setenv("CXX", "g++-13")
    monkeypatch.setattr(build_sm120.sysconfig, "get_path", lambda name: str(fake_py_inc) if name == "include" else "")
    monkeypatch.setattr(build_sm120, "resolve_pybind11_include", lambda: tmp_path)
    monkeypatch.setattr(build_sm120, "resolve_json_include", lambda: tmp_path)

    def fake_run_cmd(cmd: list[str], *, cwd: Path = mistral5_root, log: Path | None = None) -> str:
        recorded_cmds.append(cmd)
        if "-c" in cmd and "-o" in cmd:
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.write_bytes(b"obj")
            if cmd[0].endswith("nvcc"):
                return "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
            return ""
        if "-shared" in cmd:
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.write_bytes(b"so")
            return ""
        if cmd[0] == "readelf":
            return ""
        if cmd[0] == "nm":
            return "0000000000000000 T PyInit_libhyperburst_mistral5_sm120\n"
        return ""

    monkeypatch.setattr(build_sm120, "run_cmd", fake_run_cmd)
    out_so = tmp_path / "out.so"
    monkeypatch.setattr(sys, "argv", ["build_sm120.py", "--no-verify-sass", "--build-dir", str(tmp_path / "bld"), "--output", str(out_so)])
    assert build_sm120.main() == 0
    nvcc_cmds = [c for c in recorded_cmds if c[0].endswith("nvcc")]
    link_cmds = [c for c in recorded_cmds if "-shared" in c]
    assert nvcc_cmds and "-ccbin" in nvcc_cmds[0] and nvcc_cmds[0][nvcc_cmds[0].index("-ccbin") + 1] == "g++-13"
    assert link_cmds and link_cmds[0][0] == "g++-13"
    assert f"-L{fake_lib / 'stubs'}" in link_cmds[0]
    assert f"-Wl,-rpath,{fake_lib / 'stubs'}" not in link_cmds[0]

    # Test multi-word CXX="ccache g++" tokenization without -ccbin.
    recorded_cmds.clear()
    monkeypatch.setenv("CXX", "ccache g++")
    out_so2 = tmp_path / "out2.so"
    monkeypatch.setattr(sys, "argv", ["build_sm120.py", "--no-verify-sass", "--build-dir", str(tmp_path / "bld2"), "--output", str(out_so2)])
    assert build_sm120.main() == 0
    cpp_cmds = [c for c in recorded_cmds if c[0] == "ccache"]
    nvcc_cmds2 = [c for c in recorded_cmds if c[0].endswith("nvcc")]
    assert cpp_cmds and cpp_cmds[0][:2] == ["ccache", "g++"]
    assert nvcc_cmds2 and "-ccbin" not in nvcc_cmds2[0]


def test_scheduler_shut_wr_not_cancelled_and_bindings_nul_rejected(host_scheduler):
    s = host_scheduler.Engine(1)
    try:
        host_scheduler.pause()
        t = s.submit([100], max_new_tokens=1)
        host_scheduler.await_batch()

        # Peer calling shutdown(SHUT_WR) keeps read half open and must NOT cancel!
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        cli = socket.create_connection(srv.getsockname(), timeout=2)
        conn, _ = srv.accept()
        try:
            cli.shutdown(socket.SHUT_WR)
            assert t.next(timeout_ms=20, disconnect_fd=conn.fileno()) is None
            host_scheduler.resume()
            d = t.collect(disconnect_fd=conn.fileno())
            assert d.finished and d.tokens == [100]
        finally:
            conn.close()
            cli.close()
            srv.close()
    finally:
        host_scheduler.resume()
        s.close()

    with pytest.raises(ValueError, match="NUL"):
        host_scheduler.Engine(1, drafter_overlay="/tmp/bad\x00path")


def test_scheduler_radix_page_lease_sync_and_victim_invariants(tmp_path: Path):
    # Deterministic C++ verification of:
    # 1) Scheduler::available <-> Backend::leased_pages sync across turn-by-turn stepping (no std::length_error on cancel+admit).
    # 2) Radix::page_victim() skipping interior snapshots whose pages all have refs >= 2 (0 evictions on transient extend failure).
    # 3) Radix duplicate reader commits not demoting Tier 1 leaf tips to Tier 0.
    mistral5_root = Path(__file__).resolve().parents[1]
    core = mistral5_root / "csrc" / "runtime" / "core"
    serving = mistral5_root / "csrc" / "runtime" / "serving"
    cpp_test = tmp_path / "hardening_radix_sched.cpp"
    exe_path = tmp_path / "hardening_radix_sched"
    cpp_test.write_text(
        r'''
#include "backend.hpp"
#include "radix.hpp"
#include "scheduler.hpp"
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace hbm5::native {
namespace {
std::mutex g_mu;
std::condition_variable g_cv;
int g_turn = 0;
bool g_step_gate = false;
int g_allow_until_turn = 0;

class StepSyncBackend final : public Backend {
    Options o_;
    Radix radix_;
    struct Slot { Radix::Lease lease; int prompt_len = 0, max_new = 0, emitted = 0; };
    std::map<int, Slot> slots_;
public:
    explicit StepSyncBackend(const Options& o)
        : o_(o), radix_(o.page_count, o.prefix_snapshots, o.capacity) {}

    void admit(int slot, const Request& r) override {
        auto& s = slots_[slot];
        const int extra = std::min(r.max_new_tokens, o_.rounds * 4);
        radix_.open(s.lease, r.prompt, extra, true);
        s.prompt_len = int(r.prompt.size());
        s.max_new = r.max_new_tokens;
        s.emitted = 0;
    }

    std::vector<Delta> advance(std::span<const int> batch) override {
        {
            std::unique_lock lock(g_mu);
            g_cv.wait(lock, [&] { return !g_step_gate || g_turn < g_allow_until_turn; });
            ++g_turn;
            g_cv.notify_all();
        }
        std::vector<Delta> out(batch.size());
        std::vector<size_t> blocked;
        bool progressed = false;
        const int lookahead = o_.rounds * 4;
        for (size_t i = 0; i < batch.size(); ++i) {
            auto& s = slots_.at(batch[i]);
            const int cur = s.prompt_len + s.emitted;
            const int target = std::min(s.prompt_len + s.max_new, cur + lookahead);
            const int need = (target + 63) / 64;
            if (int(s.lease.pages.size()) < need && !radix_.extend(s.lease, need)) {
                blocked.push_back(i);
                continue;
            }
            progressed = true;
            const int emit = (s.max_new == 65 && s.emitted == 0) ? 65 : std::min(64, s.max_new - s.emitted);
            out[i].tokens.assign(size_t(emit), 100);
            out[i].rounds = 1;
            out[i].proposed = 3;
            out[i].accepted = 0;
            s.emitted += emit;
            out[i].finished = (s.emitted == s.max_new);
        }
        if (!blocked.empty() && !progressed) out[blocked.back()].out_of_pages = true;
        return out;
    }

    void release(int slot) noexcept override {
        if (auto it = slots_.find(slot); it != slots_.end()) {
            radix_.release(it->second.lease);
            slots_.erase(it);
        }
    }

    int leased_pages(int slot) const noexcept override {
        auto it = slots_.find(slot);
        return it == slots_.end() ? -1 : int(it->second.lease.pages.size());
    }

    Stats stats() const override { return {{"free_pages", double(radix_.available())}}; }
};
} // namespace

std::unique_ptr<Backend> make_backend(const Options& o) { return std::make_unique<StepSyncBackend>(o); }
} // namespace hbm5::native

int main() {
    using namespace hbm5::native;
    // Test 1: Radix::page_victim() must not evict interior shared snapshots (refs >= 2) when freeing 0 pages.
    {
        Radix r(32, 8, 0);
        std::vector<int32_t> p1(1100, 1000), p2(832, 2000);
        Radix::Lease l1, l2;
        r.open(l1, p1, 4, true);
        int slot = r.prepare(l1, 1100, 1100);
        assert(slot >= 0);
        r.commit(l1, p1, 1100);
        r.open(l2, p2, 4, true);
        assert(r.available() == 0);
        uint64_t ev_before = r.evictions();
        assert(!r.extend(l1, 20));
        assert(r.evictions() == ev_before);
        r.release(l1);
        r.release(l2);
    }
    // Test 2: Concurrent duplicate prefix commit must not demote Tier 1 leaf tip to Tier 0.
    {
        Radix r(64, 2, 0);
        std::vector<int32_t> base(129, 777), other(129, 888);
        base[128] = 778;
        Radix::Lease la, lb, lc;
        r.open(la, base, 4, true);
        r.open(lb, base, 4, true);
        assert(r.prepare(la, 129, 129) >= 0);
        assert(r.prepare(lb, 128, 129) >= 0);
        r.commit(la, base, 129);
        r.release(la); // slot 0 is now an unpinned Tier 1 terminal leaf tip at boundary 128
        r.commit(lb, base, 128); // lb attaches as duplicate transient reader on slot 0's node
        r.open(lc, other, 4, true);
        assert(r.prepare(lc, 65, 129) < 0); // Must NOT evict Tier 1 leaf tip slot 0
        r.release(lb);
        r.release(lc);
    }
    // Test 3: Deterministic Scheduler::available <-> Radix lease sync across A, B, C, then cancel A + admit D.
    {
        Options opt;
        opt.capacity = 3;
        opt.page_count = 6;
        opt.prefix_snapshots = 0;
        opt.prefill_chunk = 256;
        opt.rounds = 16;
        opt.spec_mode = "linear3";
        g_step_gate = true;
        g_turn = 0;
        g_allow_until_turn = 0;
        Scheduler sched(opt);
        auto a = sched.submit(Request{{100}, {}, {}, 192, 2, 0, 0.f});
        auto b = sched.submit(Request{{101}, {}, {}, 191, 2, 0, 0.f});
        auto c = sched.submit(Request{{102}, {}, {}, 65, 2, 0, 0.f});

        {
            std::lock_guard lock(g_mu);
            g_allow_until_turn = 1; // Turn 1: A, B emit 64; C finishes (65) and releases 2 pages.
        }
        g_cv.notify_all();
        assert(c->collect().finished);

        {
            std::lock_guard lock(g_mu);
            g_allow_until_turn = 2; // Turn 2: A and B both extend to 3 pages and emit 64 more (emitted=128).
        }
        g_cv.notify_all();
        {
            std::unique_lock lock(g_mu);
            g_cv.wait(lock, [] { return g_turn == 2; });
        }
        // Wait for A to publish turn 2 tokens before cancelling A and admitting D.
        auto d2 = a->next(5000);
        while (!d2 || d2->tokens.size() < 64) {
            auto more = a->next(5000);
            assert(more);
            if (!d2) d2 = more;
            else d2->tokens.insert(d2->tokens.end(), more->tokens.begin(), more->tokens.end());
        }
        auto d = sched.submit(Request{std::vector<int32_t>(192, 103), {}, {}, 1, 2, 0, 0.f});
        assert(a->cancel());
        {
            std::lock_guard lock(g_mu);
            g_step_gate = false;
        }
        g_cv.notify_all();
        assert(b->collect().finished);
        assert(d->collect().finished);
        assert(!sched.stats().at("scheduler_fatal"));
        sched.close();
    }
    return 0;
}
''',
        encoding="utf-8",
    )
    cxx = os.environ.get("CXX", "g++")
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-pthread",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{core}",
            f"-I{serving}",
            str(core / "radix.cpp"),
            str(core / "prefill.cpp"),
            str(serving / "scheduler.cpp"),
            str(cpp_test),
            "-o",
            str(exe_path),
        ],
        check=True,
    )
    subprocess.run([str(exe_path)], check=True)
