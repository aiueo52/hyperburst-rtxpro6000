#!/usr/bin/env python3
"""Portable CPU-only SM120a compiler and zero-spill SASS verifier for hyperburst (Mistral 5 Nano)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
from check_sass import inspect as inspect_sass  # noqa: E402

CUDA_UNITS = [
    "quant_gemm/sm120_quant",
    "quant_gemm/sm120_linear",
    "moe/sm120_mxfp4_latent_moe",
    "gdp/decode",
    "gdp/prefill",
    "dsa/cache",
    "dsa/select",
    "dsa/attention",
    "runtime/core/ops",
    "runtime/core/control",
    "runtime/core/sample",
    "runtime/core/vocab",
]
HOST_CORE_UNITS = [
    "checkpoint",
    "layout",
    "weights",
    "policy",
    "model",
    "graph",
    "backend",
    "radix",
    "prefill",
    "diagnostics",
]
HOST_UNITS = (
    ["gdp/layer"]
    + [f"runtime/core/{u}" for u in HOST_CORE_UNITS]
    + ["runtime/serving/scheduler", "runtime/serving/bindings"]
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cmd(cmd: list[str], *, cwd: Path = ROOT, log: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    combined = res.stdout + res.stderr
    if log is not None:
        log.write_text(shlex.join(cmd) + "\n" + combined, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {shlex.join(cmd)}\n{combined[-4000:]}")
    return combined


def detect_cuda_home() -> Path:
    candidates: list[Path] = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]))
    nvcc_in_path = shutil.which("nvcc")
    if nvcc_in_path:
        candidates.append(Path(nvcc_in_path).resolve().parents[1])
    candidates.append(Path("/usr/local/cuda"))
    seen: set[Path] = set()
    last_error: RuntimeError | None = None
    for c in candidates:
        resolved = c.resolve() if c.exists() else c
        if resolved in seen:
            continue
        seen.add(resolved)
        nvcc = c / "bin" / "nvcc"
        if nvcc.is_file() and os.access(nvcc, os.X_OK):
            try:
                verify_nvcc_sm120a(c)
                return c
            except RuntimeError as exc:
                last_error = exc
                print(f"[hyperburst-mistral5] Skipping CUDA candidate {c}: {exc}", file=sys.stderr, flush=True)
    if last_error is not None:
        raise last_error
    raise RuntimeError(
        "CUDA toolkit not found. Install CUDA 13.0+ and set CUDA_HOME or add nvcc to PATH."
    )


def resolve_cuda_paths(cuda_home: Path) -> tuple[Path, Path]:
    inc_candidates = (
        cuda_home / "include",
        cuda_home / "targets" / "x86_64-linux" / "include",
    )
    cuda_inc = next((p for p in inc_candidates if (p / "cuda_runtime_api.h").is_file()), None)
    if cuda_inc is None:
        raise RuntimeError(
            f"cuda_runtime_api.h not found under {cuda_home / 'include'} or "
            f"{cuda_home / 'targets' / 'x86_64-linux' / 'include'}"
        )
    lib_candidates = (
        cuda_home / "lib64",
        cuda_home / "lib",
        cuda_home / "targets" / "x86_64-linux" / "lib",
    )
    cuda_lib = next((p for p in lib_candidates if (p / "libcudart.so").exists()), None)
    if cuda_lib is None:
        raise RuntimeError(
            f"libcudart.so not found under {cuda_home / 'lib64'}, "
            f"{cuda_home / 'lib'}, or {cuda_home / 'targets' / 'x86_64-linux' / 'lib'}"
        )
    return cuda_inc, cuda_lib


def verify_nvcc_sm120a(cuda_home: Path) -> str:
    nvcc = cuda_home / "bin" / "nvcc"
    version_out = run_cmd([str(nvcc), "--version"])
    m = re.search(r"release\s+(\d+)\.(\d+)", version_out)
    if not m or (int(m.group(1)), int(m.group(2))) < (13, 0):
        raise RuntimeError(
            f"nvcc at {nvcc} must be CUDA 13.0+ with sm_120a support:\n{version_out}"
        )
    try:
        archs = run_cmd([str(nvcc), "--list-gpu-code"])
        if "sm_120" not in archs:
            raise RuntimeError(f"nvcc at {nvcc} does not support sm_120 / sm_120a:\n{version_out}")
    except RuntimeError as exc:
        if "does not support sm_120" in str(exc):
            raise
    return version_out.strip()


def resolve_pybind11_include() -> Path:
    if os.environ.get("HBM5_PYBIND11_INCLUDE"):
        p = Path(os.environ["HBM5_PYBIND11_INCLUDE"])
        if (p / "pybind11" / "pybind11.h").is_file():
            return p
    res = subprocess.run(
        [sys.executable, "-m", "pybind11", "--includes"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        for tok in shlex.split(res.stdout):
            if tok.startswith("-I"):
                cand = Path(tok[2:])
                if (cand / "pybind11" / "pybind11.h").is_file():
                    return cand
    for cand in (
        Path("/usr/include"),
        Path("/usr/local/include"),
        Path.home() / ".cache" / "hyperburst-mistral5" / "headers" / "pybind11" / "include",
    ):
        if (cand / "pybind11" / "pybind11.h").is_file():
            return cand
    raise RuntimeError(
        "pybind11 headers not found. Install via `pip install pybind11` or "
        "`apt install pybind11-dev`, or set HBM5_PYBIND11_INCLUDE."
    )


def resolve_json_include() -> Path:
    if os.environ.get("HBM5_JSON_INCLUDE"):
        p = Path(os.environ["HBM5_JSON_INCLUDE"])
        if (p / "nlohmann" / "json.hpp").is_file():
            return p
    for cand in (
        Path("/usr/include"),
        Path("/usr/local/include"),
        Path.home() / ".cache" / "hyperburst-mistral5" / "headers" / "nlohmann_json" / "include",
    ):
        if (cand / "nlohmann" / "json.hpp").is_file():
            return cand
    raise RuntimeError(
        "nlohmann/json.hpp not found. Install via `apt install nlohmann-json3-dev` "
        "or set HBM5_JSON_INCLUDE."
    )


def verify_sass_report(report: dict) -> None:
    ok = (
        report["passed"]
        and report["arch"] == ["sm_120a"]
        and bool(report["resources"])
        and len(report["resources"]) == report["sass_functions"]
        and all(
            v["STACK"] == v["LOCAL"] == 0 and v["REG"] > 0
            for v in report["resources"].values()
        )
        and not any(report["counts"].get(k) for k in ("LDL", "STL"))
    )
    if not ok:
        raise RuntimeError(f"SM120a zero-spill SASS verification failed for {report['binary']}")


def main() -> int:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("MAX_JOBS") or "4"),
        help="Parallel compilation jobs (default: MAX_JOBS or 4).",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=ROOT / "build",
        help="Directory for object files and build logs (default: ./build).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "python" / f"libhyperburst_mistral5_sm120{ext_suffix}",
        help=f"Output shared library path (default: ./python/libhyperburst_mistral5_sm120{ext_suffix}).",
    )
    ap.add_argument(
        "--verify-sass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run cuobjdump SASS & resource audit enforcing 0 stack / 0 spill / 0 LDL / 0 STL (default: True).",
    )
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be >= 1")

    start = time.monotonic()
    cxx_raw = os.environ.get("CXX") or "g++"
    cxx_cmd = shlex.split(cxx_raw)
    if not cxx_cmd or shutil.which(cxx_cmd[0]) is None:
        raise RuntimeError(f"C++ compiler not found: {cxx_raw!r}")
    for tool in ("readelf", "nm"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required binutils tool `{tool}` not found in PATH (install binutils)")
    py_inc = Path(sysconfig.get_path("include"))
    if not (py_inc / "Python.h").is_file():
        raise RuntimeError(f"Python development headers (Python.h) not found under {py_inc} (install python3-dev)")

    cuda_home = detect_cuda_home()
    compiler_version = verify_nvcc_sm120a(cuda_home)
    pybind_inc = resolve_pybind11_include()
    json_inc = resolve_json_include()
    cuda_inc, cuda_lib = resolve_cuda_paths(cuda_home)
    nvcc = cuda_home / "bin" / "nvcc"
    cuobjdump = cuda_home / "bin" / "cuobjdump"

    build_dir = args.build_dir.resolve()
    output_so = args.output.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)

    cu_sources = [Path("csrc") / (u + ".cu") for u in CUDA_UNITS]
    cpp_sources = [Path("csrc") / (u + ".cpp") for u in HOST_UNITS]
    sources = cu_sources + cpp_sources
    missing = [str(s) for s in sources if not (ROOT / s).is_file()]
    if missing:
        raise RuntimeError(f"Missing source units: {missing}")

    host_flags = [
        "-O3",
        "-std=c++20",
        "-fPIC",
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fvisibility=hidden",
        "-DHBM5_DIAGNOSTICS",
        "-I",
        str(cuda_inc),
        "-isystem",
        str(pybind_inc),
        "-isystem",
        str(py_inc),
        "-isystem",
        str(json_inc),
    ]
    nvcc_flags = [
        "-O3",
        "-std=c++20",
        "-gencode",
        "arch=compute_120a,code=sm_120a",
        "-Xcompiler=-fPIC",
        "-Xptxas=-v,-warn-spills",
        "-lineinfo",
    ]
    if os.environ.get("CXX") and len(cxx_cmd) == 1:
        nvcc_flags.extend(["-ccbin", cxx_cmd[0]])
    link_libs = [
        f"-L{cuda_lib}",
        f"-Wl,-rpath,{cuda_lib}",
        *( [f"-L{cuda_lib / 'stubs'}"] if (cuda_lib / "stubs" / "libcuda.so").is_file() else [] ),
        "-lcudart",
        "-lcuda",
    ]

    def compile_one(rel_src: Path) -> dict:
        is_cu = rel_src.suffix == ".cu"
        key = str(rel_src.relative_to("csrc")).replace("/", "_").replace(".", "_")
        obj = build_dir / f"{key}.o"
        tmp = build_dir / f"{key}.part.o"
        dep = build_dir / f"{key}.d"
        log = build_dir / f"{key}.log"
        if is_cu:
            cmd = [str(nvcc), *nvcc_flags, "-MMD", "-MF", str(dep), "-c", str(rel_src), "-o", str(tmp)]
        else:
            flags = (
                host_flags
                if rel_src != Path("csrc/gdp/layer.cpp")
                else [f for f in host_flags if f != "-fvisibility=hidden"]
            )
            cmd = [*cxx_cmd, *flags, "-MMD", "-MF", str(dep), "-c", str(rel_src), "-o", str(tmp)]
        out = run_cmd(cmd, cwd=ROOT, log=log)
        if is_cu:
            if "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" not in out or re.search(
                r"[1-9]\d* bytes (stack frame|spill stores|spill loads)", out
            ):
                raise RuntimeError(f"ptxas spill/stack violation in {rel_src}; inspect {log}")
        os.replace(tmp, obj)
        rec: dict = {"source": str(rel_src), "object": str(obj), "sha256": digest(obj)}
        if is_cu and args.verify_sass:
            sass = inspect_sass(obj, cuobjdump=cuobjdump)
            verify_sass_report(sass)
            rec["sass"] = sass
        return rec

    print(
        f"[hyperburst-mistral5] Compiling {len(cu_sources)} CUDA (.cu) and {len(cpp_sources)} C++ (.cpp) units "
        f"(jobs={args.jobs}, CUDA_HOME={cuda_home})...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(compile_one, s) for s in sources]
        records = [f.result() for f in futures]

    objects = [r["object"] for r in records]
    staging_so = build_dir / "libhyperburst_mistral5_sm120.staging.so"
    run_cmd([*cxx_cmd, "-shared", "-pthread", *objects, *link_libs, "-o", str(staging_so)], cwd=ROOT, log=build_dir / "link.log")

    dynamic = run_cmd(["readelf", "-d", str(staging_so)], cwd=ROOT)
    exports = run_cmd(["nm", "-D", str(staging_so)], cwd=ROOT)
    if "cublas" in (dynamic + exports).lower():
        raise RuntimeError("Unexpected cuBLAS dependency detected in linked library")
    if not re.search(r" T PyInit_libhyperburst_mistral5_sm120$", exports, re.M):
        raise RuntimeError("Missing PyInit_libhyperburst_mistral5_sm120 export in linked library")
    if re.search(r" U \S*(?:hbm5|hyperburst)", exports):
        raise RuntimeError("Unresolved internal hbm5/hyperburst symbol in linked library")

    sass_summary = None
    if args.verify_sass:
        report = inspect_sass(staging_so, cuobjdump=cuobjdump)
        verify_sass_report(report)
        obj_symbols = {
            k: v
            for r in records
            if "sass" in r
            for k, v in r["sass"]["resources"].items()
        }
        if report["resources"] != obj_symbols:
            raise RuntimeError("Linked device functions differ from audited CUDA objects")
        for req_op in ("QMMA", "HMMA", "F2FP", "ACQBULK", "PREEXIT"):
            if report["counts"].get(req_op, 0) <= 0:
                raise RuntimeError(f"Missing expected SM120a instruction {req_op} in linked SASS")
        sass_summary = {
            "arch": report["arch"],
            "sass_functions": report["sass_functions"],
            "counts": report["counts"],
            "passed": report["passed"],
        }

    shutil.move(str(staging_so), str(output_so))
    so_sha = digest(output_so)
    wall_s = time.monotonic() - start
    summary = {
        "schema": "hyperburst-mistral5.public-build.v1",
        "status": "passed",
        "cuda_units": len(cu_sources),
        "cpp_units": len(cpp_sources),
        "output": str(output_so),
        "sha256": so_sha,
        "cublas_linked": False,
        "compiler": compiler_version,
        "sass": sass_summary,
        "wall_s": round(wall_s, 3),
    }
    (build_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    n_funcs = sass_summary["sass_functions"] if sass_summary else "skipped"
    print(
        f"[hyperburst-mistral5] Built {output_so} (sha256={so_sha[:16]}..., "
        f"sm_120a_functions={n_funcs}, 0 spills, 0 cuBLAS, {wall_s:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
