"""Loopback OpenAI-compatible chat server for hyperburst & hyperloop (Mistral 5 Nano) on SM120a."""
from __future__ import annotations

import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import socket
import sys
from threading import BoundedSemaphore
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .chat import Completion, Service

LOG = logging.getLogger(__name__)
MAX_BODY = 64 << 20


def _dump(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _error(message: str, error_type: str, code: int) -> dict:
    return {"error": {"message": message, "type": error_type, "param": None, "code": code}}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hyperburst-mistral-5-nano"
    sys_version = ""
    timeout = 30

    @property
    def service(self) -> Service:
        return self.server.service

    def log_message(self, format, *args):
        LOG.debug(format, *args)

    def _send(self, status: int, body: dict) -> None:
        data = _dump(body)
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        from .chat import MODEL_ID

        if self.path == "/v1/models":
            model = {"object": "model", "id": MODEL_ID, "owned_by": "mistralai",
                     "created": self.service.created}
            self._send(200, {"object": "list", "data": [model]})
        elif self.path == "/health":
            stats = self.service.engine.stats()
            live = not (stats["scheduler_closed"] or stats["scheduler_fatal"])
            self._send(200 if live else 503, {"status": "ok" if live else "unavailable"})
        elif self.path == "/stats":
            self._send(200, self.service.engine.stats())
        else:
            self._send(404, _error("unknown route", "invalid_request_error", 404))

    def _body(self) -> dict:
        from .chat import BadRequest

        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1:
            raise BadRequest("expected a single Content-Length")
        if self.headers.get_content_type() != "application/json":
            raise BadRequest("expected application/json")
        try:
            n = int(lengths[0])
            if not 0 < n <= MAX_BODY:
                raise BadRequest("request size must be between 1 byte and 64 MiB")
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise BadRequest("truncated request body")

            def reject_constant(_):
                raise BadRequest("non-finite JSON value")
            return json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
        except BadRequest:
            raise
        except (UnicodeError, ValueError, RecursionError) as error:
            raise BadRequest("invalid JSON body") from error

    def _stream(self, job: Completion, fd: int) -> None:
        from .parsing import InvalidOutput

        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event in job.events(fd):
                self.wfile.write(b"data: " + _dump(event) + b"\n\n")
                self.wfile.flush()
        except (ConnectionError, TimeoutError):
            raise
        except Exception as exc:
            name = type(exc).__name__
            if name == "Cancelled":
                raise
            if name == "Overloaded":
                report = job.failure(_error("admission queue full", "rate_limit_error", 429))
            else:
                LOG.error("stream failed (%s)", name)
                msg = str(exc) if isinstance(exc, InvalidOutput) else "native stream failed"
                report = job.failure(_error(msg, "server_error", 500))
            self.wfile.write(b"data: " + _dump(report) + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_POST(self):
        from .chat import BadRequest, UnknownModel
        from .parsing import InvalidOutput

        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self._send(404, _error("unknown route", "invalid_request_error", 404))
            return
        job = None
        try:
            body = self._body()
            job = (
                self.service.start_completion(body)
                if self.path == "/v1/completions"
                else self.service.start(body)
            )
            fd = self.connection.fileno()
            if job.chat.stream:
                self._stream(job, fd)
            else:
                self._send(200, job.result(fd))
        except UnknownModel as exc:
            self._send(404, _error(str(exc), "invalid_request_error", 404))
        except BadRequest as exc:
            self._send(400, _error(str(exc), "invalid_request_error", 400))
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except InvalidOutput as exc:
            error = _error(str(exc), "server_error", 500)
            self._send(500, job.failure(error) if job is not None else error)
        except Exception as exc:
            name = type(exc).__name__
            if name == "Overloaded":
                self._send(429, _error("admission queue full", "rate_limit_error", 429))
            elif name == "Cancelled":
                self.close_connection = True
            else:
                LOG.error("request failed (%s)", name)
                error = _error("inference request failed", "server_error", 500)
                self._send(500, job.failure(error) if job is not None else error)
        finally:
            if job is not None:
                job.ticket.cancel()


class _Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = False
    block_on_close = True

    def __init__(self, engine, host: str, port: int, vision: str, *, tok=None, answer_room: str | int = "auto"):
        from .chat import Service

        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("this server is restricted to IPv4 loopback")
        self.service = Service(engine, vision=vision, tok=tok, answer_room=answer_room)
        self._clients = BoundedSemaphore(128)
        super().__init__((host, port), _Handler)

    def process_request(self, request, client_address):
        if not self._clients.acquire(blocking=False):
            try:
                request.settimeout(2.0)
                body = _dump(_error("HTTP client limit reached", "server_error", 503))
                head = ("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n"
                        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n")
                request.sendall(head.encode() + body)
            except (ConnectionError, TimeoutError):
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._clients.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._clients.release()


def make_server(engine, host: str = "127.0.0.1", port: int = 0, *, vision: str = "cpu", tok=None,
                answer_room: str | int = "auto"):
    """Return a bound loopback server. The caller owns the engine lifetime and starts serving."""
    return _Server(engine, host, port, vision, tok=tok, answer_room=answer_room)


def default_overlay_dir(overlay_dir: str | Path | None = None) -> Path:
    """Resolve the overlay root directory from CLI, HBM5_OVERLAY_DIR, or <mistral5_root>/overlays."""
    raw = overlay_dir or os.environ.get("HBM5_OVERLAY_DIR")
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[2] / "overlays"


def resolve_loop_overlay(mode: str | None, overlay: str | None, overlay_dir: str | Path | None = None) -> str | None:
    """Resolve the hyperloop bridge directory, custom path, or identity replay."""
    if overlay == "none":
        return None
    if overlay is None and not mode:
        return None
    if overlay is not None and (overlay not in ("default", "hyperloop") or Path(overlay).is_dir()):
        return overlay
    path = default_overlay_dir(overlay_dir) / "hyperloop"
    if overlay is None and not (path / "manifest.json").is_file():
        return None
    return str(path)


def build_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "localhost"))
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--model-path", default=None, metavar="DIR",
                     help="Path to NemoChonk-Nano-95B-A7B-Preview checkpoint directory "
                          "(overrides HBM5_MODEL_PATH / TARGET_MODEL).")
    cli.add_argument("--overlay-dir", default=None, metavar="DIR",
                     help="Root directory containing mtp_dual_d8/ and hyperloop/ "
                          "(defaults to HBM5_OVERLAY_DIR or ./overlays).")
    cli.add_argument("--capacity", type=int, default=8)
    cli.add_argument("--page-count", type=int, default=16384)
    cli.add_argument("--prefix-snapshots", type=int, default=64)
    cli.add_argument("--prefill-chunk", type=int, default=256)
    cli.add_argument("--rounds", type=int, default=4)
    cli.add_argument("--precision", choices=("normal", "turbo", "hyper"))
    cli.add_argument("--mode", choices=("hyperloop",))
    cli.add_argument("--submoe-k-root", type=int)
    cli.add_argument("--submoe-k-spec", type=int)
    cli.add_argument("--submoe-mass", type=float)
    cli.add_argument("--submoe-tau-cold", type=float)
    cli.add_argument("--submoe-beta", type=float)
    cli.add_argument("--submoe-early-layers", type=int, choices=range(29))
    cli.add_argument("--submoe-early-spec", type=int, choices=range(3, 11))
    cli.add_argument("--gdp-fp8-layers", type=int, choices=range(1, 33))
    cli.add_argument("--hyper-l2-mib", type=int)
    cli.add_argument("--draft-min-depth", type=int, choices=range(2, 9))
    cli.add_argument("--loop-steps", type=int, choices=(1, 2))
    cli.add_argument("--loop-tail", type=int)
    cli.add_argument("--loop-overlay",
                     help="Bridge directory or default. --mode hyperloop requires <overlay-dir>/hyperloop "
                          "unless --loop-overlay none is passed for identity replay.")
    cli.add_argument("--loop-reuse-experts", nargs="?", const="on", choices=("on", "off", "auto"))
    cli.add_argument("--verifier", "--spec-mode", dest="spec_mode",
                     choices=("linear3", "linear6", "linear8", "tree8", "tree16"), default=None,
                     help="D8 defaults to tree8 with adaptive depth. linear8 verifies the root and seven proposals. "
                          "Shared trees serve up to four active clients. Larger batches use linear3.")
    cli.add_argument("--draft-shortlist", choices=("rank", "model"), default="model")
    cli.add_argument("--drafter-overlay", default=None, metavar="DIR",
                     help="Drafter overlay directory (e.g. ./overlays/mtp_dual_d8). "
                          "Stock, d6 and litetree_v2 modes are also supported.")
    cli.add_argument("--drafter-mode", choices=("auto", "d8", "d6", "litetree_v2", "litetree", "stock"),
                     default="auto", help="Auto uses D8 for mtp_dual_d8 releases, D6 for v1, or stock without an overlay.")
    cli.add_argument("--draft-fp4", action=argparse.BooleanOptionalAction, default=None,
                     help="Compress the D8 shortlist and, in one-pass hyper, the MTP input and shared FFN.")
    cli.add_argument("--draft-gamma", type=float, default=1.,
                     help="Multiply D8 proposal temperature only. The full target uses the request temperature.")
    cli.add_argument("--draft-think-gap", type=float,
                     help="Greedy tree8 span sibling threshold during reasoning. Zero disables the fallback.")
    cli.add_argument("--draft-min-gap", type=float, default=None,
                     help="Skip deeper steps after the minimum depth if the best top-2 logit gap is smaller. "
                          "Defaults to 4 for automatic D8 chain and 0.5 for tree16. Set 0 to disable confidence stops.")
    cli.add_argument("--drafter-topology", choices=("chain", "dp", "dp_hybrid", "span_hybrid"),
                     help="Use a chain with side branches and history, or the released rank tree.")
    cli.add_argument("--drafter-path", default="", help="Override the directory of the validated drafter release.")
    cli.add_argument("--history-policy", choices=("off", "vote4", "switch8"), default="off",
                     help="Optional committed-history proposals. Use vote4 with linear3 or switch8 with tree8.")
    cli.add_argument("--tree-width", type=int, default=1,
                     help="legacy independent branch width, for linear3 only")
    cli.add_argument("--vision", choices=("cpu", "cuda", "off"), default="cpu")
    cli.add_argument("--answer-room", default="auto",
                     help="Reserve output tokens for the answer after [/THINK]: 'auto' (default) or an integer N >= 0 "
                          "(0 disables automatic thinking budget reservation).")
    return cli


def resolve_engine_kwargs(cli: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[argparse.Namespace, dict]:
    """Validate CLI options and compute keyword arguments for libhyperburst_mistral5_sm120.Engine."""
    raw_room = getattr(args, "answer_room", "auto")
    if raw_room != "auto":
        try:
            room_val = int(raw_room) if isinstance(raw_room, str) else raw_room
        except ValueError:
            room_val = -1
        if type(room_val) is not int or not 0 <= room_val < (1 << 20):
            cli.error("--answer-room must be 'auto' or an integer in [0, 1048575]")
        args.answer_room = room_val
    if not 0 <= args.port <= 65535:
        cli.error("--port must be between 0 and 65535")
    if not 1 <= args.capacity <= 64:
        cli.error("--capacity must be between 1 and 64")
    if not 1 <= args.page_count <= 1048448:
        cli.error("--page-count must be between 1 and 1048448")
    if not 0 <= args.prefix_snapshots <= 8192:
        cli.error("--prefix-snapshots must be between 0 and 8192")
    if not 64 <= args.prefill_chunk <= 4096 or args.prefill_chunk % 64:
        cli.error("--prefill-chunk must be a multiple of 64 in [64, 4096]")
    if not 1 <= args.rounds <= 16:
        cli.error("--rounds must be between 1 and 16")
    if args.tree_width != 1 and not 4 <= args.tree_width <= 12:
        cli.error("--tree-width must be 1 or between 4 and 12")
    if args.submoe_k_root is not None and not 4 <= args.submoe_k_root <= 10:
        cli.error("--submoe-k-root must be between 4 and 10")
    if args.submoe_k_spec is not None and not 3 <= args.submoe_k_spec <= 10:
        cli.error("--submoe-k-spec must be between 3 and 10")
    if args.submoe_mass is not None and (not math.isfinite(args.submoe_mass) or not 0 < args.submoe_mass <= 1):
        cli.error("--submoe-mass must be finite and in (0, 1]")
    if args.submoe_tau_cold is not None and (not math.isfinite(args.submoe_tau_cold) or not 0 <= args.submoe_tau_cold <= 1):
        cli.error("--submoe-tau-cold must be finite and in [0, 1]")
    if args.submoe_beta is not None and not math.isfinite(args.submoe_beta):
        cli.error("--submoe-beta must be finite and in [0, 1]")
    if not math.isfinite(args.draft_gamma):
        cli.error("--draft-gamma must be finite and between 0.25 and 4")
    if args.draft_think_gap is not None and not math.isfinite(args.draft_think_gap):
        cli.error("--draft-think-gap must be finite and in [0, 1000000]")
    if args.draft_min_gap is not None and not math.isfinite(args.draft_min_gap):
        cli.error("draft logit gap must be finite and between 0 and 1000000")

    if args.model_path:
        os.environ["HBM5_MODEL_PATH"] = str(Path(args.model_path))
    if args.overlay_dir:
        os.environ["HBM5_OVERLAY_DIR"] = str(Path(args.overlay_dir))
    if args.spec_mode not in (None, "linear3") and args.tree_width != 1:
        cli.error("shared-prefix verification requires --tree-width 1")
    args.precision = args.precision or ("hyper" if args.mode else "normal")
    if args.mode:
        if args.loop_steps == 1:
            cli.error("--mode hyperloop requires --loop-steps 2")
        args.loop_steps = 2
    raw_loop_overlay = args.loop_overlay
    args.loop_overlay = resolve_loop_overlay(args.mode, raw_loop_overlay, args.overlay_dir)
    if args.mode == "hyperloop" and raw_loop_overlay != "none":
        if not args.loop_overlay or not (Path(args.loop_overlay) / "manifest.json").is_file():
            missing_loop = (
                Path(args.loop_overlay) / "manifest.json"
                if args.loop_overlay
                else default_overlay_dir(args.overlay_dir) / "hyperloop" / "manifest.json"
            )
            cli.error(
                f"--mode hyperloop requires learned bridge manifest at {missing_loop} "
                "(download aiueo52/Mistral-5-Nano-hyperburst into ./overlays, or pass --loop-overlay none for identity replay)"
            )
    if args.loop_overlay and args.loop_steps != 2:
        cli.error("--loop-overlay requires --loop-steps 2")
    if args.loop_tail is not None and not 1 <= args.loop_tail <= 72:
        cli.error("--loop-tail must be between 1 and 72")
    extra = {k: v for k, v in vars(args).items() if v is not None and k.startswith(("submoe_", "loop_"))}
    if args.precision != "hyper" and any(k.startswith("submoe_") for k in extra):
        cli.error("SubMoE controls require --precision hyper")
    if args.submoe_beta is not None and not 0 <= args.submoe_beta <= 1:
        cli.error("--submoe-beta must be in [0, 1]")
    if args.hyper_l2_mib is not None:
        if args.precision != "hyper" or not 1 <= args.hyper_l2_mib <= 80:
            cli.error("--hyper-l2-mib requires hyper and a size in [1, 80]")
        extra["hyper_l2_mib"] = args.hyper_l2_mib
    if args.gdp_fp8_layers is not None:
        if args.precision != "hyper":
            cli.error("--gdp-fp8-layers requires hyper")
        extra["gdp_fp8_layers"] = args.gdp_fp8_layers
    # Keep explicit legacy, history and multi-branch requests independent.
    auto_base = (args.precision == "hyper" and args.drafter_overlay is None
                 and args.drafter_mode == "auto" and not args.drafter_path
                 and args.tree_width == 1 and args.history_policy == "off"
                 and args.draft_shortlist == "model")
    automatic = auto_base and args.spec_mode in (None, "tree8", "tree16")
    auto_linear8 = auto_base and args.spec_mode == "linear8"
    if automatic or auto_linear8:
        args.drafter_overlay = str(default_overlay_dir(args.overlay_dir) / "mtp_dual_d8")
        if args.drafter_topology is None:
            args.drafter_topology = "span_hybrid" if automatic else "chain"
        if args.draft_fp4 is None:
            args.draft_fp4 = True
    elif args.drafter_overlay is None:
        args.drafter_overlay = "stock"
    mode, path = args.drafter_mode, args.drafter_path
    if args.drafter_overlay in ("d6", "litetree", "d8", "litetree_v2"):
        if mode not in ("auto", args.drafter_overlay):
            cli.error("conflicting drafter modes")
        mode = args.drafter_overlay
    elif args.drafter_overlay != "stock":
        if not args.drafter_overlay or (path and Path(path) != Path(args.drafter_overlay)):
            cli.error("provide at most one overlay directory (--drafter-overlay DIR or --drafter-path DIR)")
        path = args.drafter_overlay
        if (automatic or auto_linear8) and not (Path(path) / "m5_d8_step_adapters.safetensors").is_file():
            expected_d8 = Path(path) / "m5_d8_step_adapters.safetensors"
            cli.error(
                f"--precision hyper requires D8 drafter weights at {expected_d8} "
                "(download aiueo52/Mistral-5-Nano-hyperburst into ./overlays, pass --overlay-dir DIR, or pass --drafter-overlay stock)"
            )
        if not Path(path).is_dir():
            cli.error(f"--drafter-overlay directory not found: {path} (or pass stock / d6 / litetree_v2)")
    elif mode == "auto":
        mode = "stock"
    d8 = mode == "d8" or (mode == "auto" and path and
                          (Path(path) / "m5_d8_step_adapters.safetensors").is_file())
    if args.drafter_topology is None:
        args.drafter_topology = ("span_hybrid" if args.precision == "hyper" and d8
                                 and args.spec_mode in (None, "tree8", "tree16") else "chain")
    if args.drafter_topology == "span_hybrid":
        if not d8 or args.precision != "hyper" or args.spec_mode not in (None, "tree8", "tree16"):
            cli.error("span_hybrid requires hyper and a D8 tree verifier")
        if args.spec_mode != "tree16" and args.draft_min_gap is None:
            args.draft_min_gap = 1.
        if args.draft_min_gap and args.draft_min_depth is None:
            args.draft_min_depth = 5
    if args.spec_mode is None:
        args.spec_mode = "tree8" if d8 else "linear3"
        if d8 and args.drafter_topology == "chain" and args.draft_min_gap is None:
            args.draft_min_gap = 4.0
    if args.spec_mode == "linear8" and (not d8 or args.drafter_topology != "chain"):
        cli.error("linear8 requires D8 and chain topology")
    if args.draft_min_depth is not None:
        if (args.precision != "hyper" or not d8 or not args.draft_min_gap
                or args.spec_mode not in ("tree8", "tree16")
                or (args.spec_mode == "tree8" and args.draft_min_depth > 7)):
            cli.error("--draft-min-depth requires hyper, a D8 tree, positive gap and a reachable depth")
        extra["draft_min_depth"] = args.draft_min_depth
    if mode == "stock":
        if path or args.drafter_topology != "chain":
            cli.error("stock mode requires no overlay and chain topology")
    else:
        if not path and mode in ("d8", "litetree_v2"):
            candidate_d8 = default_overlay_dir(args.overlay_dir) / "mtp_dual_d8"
            if (candidate_d8 / "m5_d8_step_adapters.safetensors").is_file():
                path = str(candidate_d8)
            else:
                cli.error(f"--drafter-overlay {mode} requires --drafter-path DIR (or pass --drafter-overlay DIR)")
        if not path and mode in ("d6", "litetree"):
            candidate_v1 = default_overlay_dir(args.overlay_dir) / "mtp_dual_d8"
            if (candidate_v1 / "manifest.json").is_file():
                path = str(candidate_v1)
            else:
                cli.error(f"--drafter-overlay {mode} requires --drafter-path DIR (or pass --drafter-overlay DIR)")
        if args.tree_width != 1 or args.history_policy != "off" or args.draft_shortlist != "model":
            cli.error("overlay drafter requires --tree-width 1, --history-policy off and --draft-shortlist model")
        if args.drafter_topology == "dp_hybrid" and (not d8 or (args.draft_min_gap and args.draft_min_depth is None)):
            cli.error("dp_hybrid requires D8 and an explicit minimum depth for positive gaps")
        if args.drafter_topology != "chain" and args.spec_mode not in ("tree8", "tree16"):
            cli.error("--drafter-topology dp requires --verifier tree8 or tree16")
        if mode in ("d6", "litetree") and args.drafter_overlay in ("d6", "litetree"):
            extra.update(drafter_overlay=mode, drafter_topology=args.drafter_topology, drafter_path=path)
        else:
            extra.update(drafter_overlay=path or mode, drafter_topology=args.drafter_topology,
                         drafter_mode=mode)
    if args.draft_fp4:
        if not d8:
            cli.error("--draft-fp4 requires D8")
        extra["draft_fp4"] = True
    if args.draft_gamma != 1.:
        if not d8 or not 0.25 <= args.draft_gamma <= 4.:
            cli.error("--draft-gamma requires D8 and a finite multiplier between 0.25 and 4")
        extra["draft_gamma"] = args.draft_gamma
    if args.draft_think_gap is not None:
        if not 0 <= args.draft_think_gap <= 1e6 or args.drafter_topology != "span_hybrid" or args.spec_mode != "tree8":
            cli.error("--draft-think-gap requires span_hybrid tree8 and a finite value in [0, 1000000]")
        extra["draft_think_gap"] = args.draft_think_gap
    elif args.drafter_topology == "span_hybrid" and args.spec_mode == "tree8":
        extra["draft_think_gap"] = 1.25 if args.loop_steps == 2 else 1.5
    if args.draft_min_gap is not None:
        if not 0 <= args.draft_min_gap <= 1e6:
            cli.error("draft logit gap must be finite and between 0 and 1000000")
        if args.draft_min_gap and (args.spec_mode == "linear3" or args.history_policy != "off"):
            cli.error("deep confidence stops require a shared verifier and --history-policy off")
        extra["draft_min_gap"] = args.draft_min_gap
    if args.history_policy != "off":
        required = "linear3" if args.history_policy == "vote4" else "tree8"
        if args.tree_width != 1 or args.spec_mode != required:
            cli.error(f"--history-policy {args.history_policy} requires --spec-mode {required} and --tree-width 1")
        extra["history_policy"] = args.history_policy
    engine_kwargs = dict(
        capacity=args.capacity,
        page_count=args.page_count,
        prefix_snapshots=args.prefix_snapshots,
        prefill_chunk=args.prefill_chunk,
        rounds=args.rounds,
        tree_width=args.tree_width,
        precision=args.precision,
        spec_mode=args.spec_mode,
        draft_shortlist=args.draft_shortlist,
        **extra,
    )
    return args, engine_kwargs


def preflight(cli: argparse.ArgumentParser, args: argparse.Namespace, engine_kwargs: dict):
    """Verify native module, checkpoint/tokenizer, OpenSSL, and TCP port before GPU allocation."""
    py_root = str(Path(__file__).resolve().parents[1])
    if py_root not in sys.path:
        sys.path.insert(0, py_root)
    try:
        import libhyperburst_mistral5_sm120  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == "libhyperburst_mistral5_sm120":
            cli.error(
                "libhyperburst_mistral5_sm120 extension not found; compile it first with "
                "`python3 build_sm120.py --jobs 4 --verify-sass`"
            )
        raise

    from .model_config import INDEX, model_dir, tokenizer
    from .parsing import check_tekken

    try:
        root = model_dir()
    except RuntimeError as exc:
        cli.error(str(exc))
    if not root.is_dir():
        cli.error(f"model directory does not exist: {root}")
    for fname in ("params.json", "tekken.json", INDEX):
        if not (root / fname).is_file():
            cli.error(f"missing {fname} in model directory: {root}")
    try:
        tok = tokenizer(root)
        check_tekken(tok)
    except Exception as exc:
        cli.error(f"failed to load Tekken tokenizer from {root / 'tekken.json'}: {exc}")

    uses_overlays = engine_kwargs.get("drafter_overlay", "stock") != "stock" or bool(engine_kwargs.get("loop_overlay"))
    if uses_overlays:
        try:
            ctypes.CDLL("libcrypto.so.3")
        except OSError as exc:
            cli.error(f"overlay SHA-256 verification requires libcrypto.so.3 (on Debian/Ubuntu: apt install libssl3): {exc}")

    if args.port != 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((args.host, args.port))
            except OSError as exc:
                cli.error(f"cannot bind {args.host}:{args.port}: {exc}")
    return tok


def main(argv: list[str] | None = None):
    cli = build_parser()
    args, engine_kwargs = resolve_engine_kwargs(cli, cli.parse_args(argv))
    tok = preflight(cli, args, engine_kwargs)
    from libhyperburst_mistral5_sm120 import Engine

    engine = Engine(**engine_kwargs)
    try:
        make_kw = {"vision": args.vision, "tok": tok}
        if args.answer_room != "auto":
            make_kw["answer_room"] = args.answer_room
        server = make_server(engine, args.host, args.port, **make_kw)
    except BaseException:
        engine.close()
        raise
    with server:
        from .chat import MODEL_ID

        try:
            extra_info = {k: v for k, v in engine_kwargs.items() if k not in {
                "capacity", "page_count", "prefix_snapshots", "prefill_chunk",
                "rounds", "tree_width", "precision", "spec_mode", "draft_shortlist",
            }}
            if engine_kwargs.get("loop_steps") == 2 and "loop_overlay" not in extra_info:
                extra_info["loop_overlay"] = "none"
            print(json.dumps({
                "address": list(server.server_address),
                "model": MODEL_ID,
                "mode": args.mode or args.precision,
                "vision": args.vision,
                "answer_room": args.answer_room,
                "precision": args.precision,
                "spec_mode": args.spec_mode,
                "draft_shortlist": args.draft_shortlist,
                **extra_info,
            }), flush=True)
            server.serve_forever()
        finally:
            engine.close()


if __name__ == "__main__":
    main()
