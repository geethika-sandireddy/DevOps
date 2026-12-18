# Checks that every kernel setting gives the same answer as numpy.
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "build" / "bench"


def run_bench(n, extra_args):
    """write random A and B, run bench on them, return C that bench wrote"""
    rng = np.random.default_rng(0)
    A = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    B = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        a_path = Path(d) / "a.bin"
        b_path = Path(d) / "b.bin"
        c_path = Path(d) / "c.bin"
        A.tofile(a_path)
        B.tofile(b_path)
        cmd = [str(BENCH), "--n", str(n), "--repeats", "1", "--nocheck",
               "--in", str(a_path), str(b_path), "--out", str(c_path)] + extra_args
        subprocess.run(cmd, check=True, capture_output=True)
        C = np.fromfile(c_path, dtype=np.float32).reshape(n, n)
    return A, B, C


def test_naive_matches_numpy():
    A, B, C = run_bench(64, [])
    assert np.allclose(C, A @ B, atol=1e-3)


@pytest.mark.parametrize("n", [64, 100, 129])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("tile", [8, 32, 50])
def test_tiled_matches_numpy(n, order, tile):
    args = ["--ti", str(tile), "--tj", str(tile), "--tk", str(tile),
            "--order", str(order)]
    A, B, C = run_bench(n, args)
    assert np.allclose(C, A @ B, atol=1e-3)


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("unroll", [1, 2, 4, 8])
def test_unroll_matches_numpy(order, unroll):
    # n = 101 is not a multiple of the unroll factor, so the leftover loop runs too
    args = ["--ti", "32", "--tj", "32", "--tk", "32", "--order", str(order),
            "--unroll", str(unroll)]
    A, B, C = run_bench(101, args)
    assert np.allclose(C, A @ B, atol=1e-3)


@pytest.mark.parametrize("n", [64, 101, 130])
@pytest.mark.parametrize("tile", [8, 32, 64])
def test_simd_matches_numpy(n, tile):
    args = ["--ti", str(tile), "--tj", str(tile), "--tk", str(tile), "--simd", "1"]
    A, B, C = run_bench(n, args)
    assert np.allclose(C, A @ B, atol=1e-3)


@pytest.mark.parametrize("threads", [1, 2, 3, 4])
@pytest.mark.parametrize("simd", [0, 1])
def test_threads_match_numpy(threads, simd):
    # 130 rows does not split evenly, so the last thread gets fewer rows
    args = ["--ti", "16", "--tj", "32", "--tk", "32", "--simd", str(simd),
            "--threads", str(threads)]
    A, B, C = run_bench(130, args)
    assert np.allclose(C, A @ B, atol=1e-3)
