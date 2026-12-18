# The list of settings the tuner is allowed to try.
import itertools
import os

TILES = [16, 32, 64, 128]
ORDERS = [0, 1]
UNROLLS = [1, 2, 4, 8]
SIMDS = [0, 1]


def thread_options():
    cpus = os.cpu_count() or 1
    options = [1]
    t = 2
    while t <= cpus and t <= 8:
        options.append(t)
        t *= 2
    return options


def all_configs():
    """every combination of settings, as a list of dicts"""
    configs = []
    for ti, tj, tk, order, unroll, simd, threads in itertools.product(
            TILES, TILES, TILES, ORDERS, UNROLLS, SIMDS, thread_options()):
        configs.append({
            "ti": ti, "tj": tj, "tk": tk, "order": order,
            "unroll": unroll, "simd": simd, "threads": threads,
        })
    return configs
