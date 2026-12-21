#!/usr/bin/env python3
"""Report and enforce the SM120a zero-spill SASS contract on compiled objects."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def find_cuobjdump(explicit: str | Path | None = None) -> Path:
    """Resolve cuobjdump from explicit path, CUOBJDUMP, CUDA_HOME, PATH, or /usr/local/cuda."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("CUOBJDUMP"):
        candidates.append(Path(os.environ["CUOBJDUMP"]))
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]) / "bin" / "cuobjdump")
    which = shutil.which("cuobjdump")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/usr/local/cuda/bin/cuobjdump"))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("cuobjdump not found; set CUDA_HOME or add CUDA bin/ to PATH")


def inspect(binary: str | Path, cuobjdump: str | Path | None = None) -> dict:
    """Inspect SM120a SASS and resource usage, verifying 0 STACK, 0 LOCAL, 0 LDL, 0 STL."""
    dump_bin = find_cuobjdump(cuobjdump)
    target = Path(binary)

    def dump(mode: str) -> str:
        result = subprocess.run(
            [str(dump_bin), "--dump-" + mode, str(target)],
            check=True,
            text=True,
            capture_output=True,
        )
        if not result.stdout.strip() or "error" in result.stderr.lower():
            raise RuntimeError(f"invalid {mode} output {result.stderr!r}")
        return result.stdout

    usage = dump("resource-usage")
    sass = dump("sass")
    arch = sorted(set(re.findall(r"arch\s*=\s*(sm_\w+)", usage)))
    funcs = re.findall(r"^\s*Function\s+([^:\n]+):\s*\n\s*([^\n]+)", usage, re.M)
    resources = {
        symbol: {
            k: int(v)
            for k, v in re.findall(r"\b(REG|STACK|LOCAL|SHARED):\s*(\d+)", properties)
        }
        for symbol, properties in funcs
    }
    counters = Counter(
        re.findall(
            r"\b(HMMA|QMMA|OMMA|IMMA|F2FP|LDL|STL|GRIDDEPCONTROL|ACQBULK|PREEXIT)\b",
            sass,
        )
    )
    symbols = re.findall(r"Function\s*:\s*(\S+)", sass)
    ok = (
        arch == ["sm_120a"]
        and bool(resources)
        and len(funcs) == len(resources)
        and set(symbols) == set(resources)
        and all(
            r.get("STACK") == r.get("LOCAL") == 0 and r.get("REG", 0) > 0
            for r in resources.values()
        )
        and not (counters["LDL"] or counters["STL"])
    )
    return {
        "binary": str(target),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "arch": arch,
        "resources": resources,
        "sass_functions": len(symbols),
        "counts": dict(counters),
        "passed": ok,
    }


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("objects", type=Path, nargs="+")
    cli.add_argument("--cuobjdump", type=Path, default=None)
    cli.add_argument("--output", type=Path, default=None)
    cli.add_argument("--require", nargs="*", default=[])
    opts = cli.parse_args()
    out = [inspect(b, cuobjdump=opts.cuobjdump) for b in opts.objects]
    for o in out:
        print(
            o["binary"],
            o["arch"],
            len(o["resources"]),
            "functions",
            o["counts"],
            "PASS" if o["passed"] else "FAIL",
        )
    missing = [op for op in opts.require if not any(x["counts"].get(op) for x in out)]
    if missing:
        print("Missing opcodes", missing, file=sys.stderr)
    passed = all(o["passed"] for o in out) and not missing
    if opts.output:
        opts.output.write_text(
            json.dumps({"reports": out, "missing": missing, "passed": passed}, indent=2) + "\n",
            encoding="utf-8",
        )
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
