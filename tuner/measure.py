# Runs the bench program for one config and gives back the numbers.
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "build" / "bench"


def measure(n, cfg, repeats=3, check=False):
    cmd = [str(BENCH), "--n", str(n), "--repeats", str(repeats),
           "--ti", str(cfg["ti"]), "--tj", str(cfg["tj"]), "--tk", str(cfg["tk"]),
           "--order", str(cfg["order"]), "--unroll", str(cfg["unroll"]),
           "--simd", str(cfg["simd"]), "--threads", str(cfg["threads"])]
    if not check:
        cmd.append("--nocheck")
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    header, row = out.strip().split("\n")
    result = dict(zip(header.split(","), row.split(",")))
    return {
        "median_ms": float(result["median_ms"]),
        "min_ms": float(result["min_ms"]),
        "gflops": float(result["gflops"]),
        "max_err": float(result["max_err"]),
    }
