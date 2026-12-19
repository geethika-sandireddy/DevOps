# The real tuner: finds a fast config for this computer by measuring a few configs,
# letting the cost model guess the rest, and measuring the best guesses.
# Usage: python3 tuner/tune.py --n 512 --random 40 --top 15
import argparse
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_model
import db
import measure
import space


def naive_time(n, repeats):
    """time of the plain triple loop, for comparison"""
    out = subprocess.run([str(measure.BENCH), "--n", str(n), "--repeats", str(repeats), "--nocheck"],
                         check=True, capture_output=True, text=True).stdout
    header, row = out.strip().split("\n")
    result = dict(zip(header.split(","), row.split(",")))
    return float(result["median_ms"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--random", type=int, default=40, help="random configs to measure first")
    parser.add_argument("--top", type=int, default=15, help="configs to measure that the model likes")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    random.seed(0)
    configs = space.all_configs()
    conn = db.connect()
    measured = {}

    def run(cfg):
        key = tuple(sorted(cfg.items()))
        if key not in measured:
            result = measure.measure(args.n, cfg, args.repeats)
            db.save(conn, args.n, cfg, result)
            measured[key] = (cfg, result["median_ms"])
        return measured[key][1]

    print(f"step 1: measuring {args.random} random configs")
    for cfg in random.sample(configs, args.random):
        run(cfg)

    print("step 2: training the cost model")
    train_cfgs = [v[0] for v in measured.values()]
    train_times = [v[1] for v in measured.values()]
    model = cost_model.train(train_cfgs, train_times)

    print(f"step 3: measuring the {args.top} configs the model thinks are fastest")
    predicted = cost_model.predict(model, configs)
    for idx in np.argsort(predicted)[: args.top]:
        run(configs[idx])

    best_cfg, best_time = min(measured.values(), key=lambda v: v[1])
    conn.commit()

    # make sure the winner still gives the right answer
    check = measure.measure(args.n, best_cfg, 1, check=True)
    base = naive_time(args.n, args.repeats)

    print()
    print("measured", len(measured), "of", len(configs), "configs")
    print("best config:", best_cfg)
    print(f"best time : {best_time:.3f} ms")
    print(f"naive time: {base:.3f} ms  ->  speedup {base / best_time:.1f}x")
    print(f"max error vs naive: {check['max_err']:.6f}")


if __name__ == "__main__":
    main()
