# The cache simulator should show that tiling cuts cache misses.
import subprocess
from pathlib import Path

SIM = Path(__file__).resolve().parent.parent / "build" / "cache_sim"


def miss_rate(*args):
    out = subprocess.run([str(SIM)] + [str(a) for a in args],
                         check=True, capture_output=True, text=True).stdout
    return float(out.strip().split("miss_rate=")[1].rstrip("%"))


def test_tiling_has_fewer_misses_than_naive():
    naive = miss_rate(128, 0, 0, 0, 0)
    tiled = miss_rate(128, 32, 32, 32, 1)
    assert tiled < naive
