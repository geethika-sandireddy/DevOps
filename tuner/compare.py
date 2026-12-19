# Compares ways of searching, using the measurements already saved in the database.
# "Measuring" a config here just means looking up its saved time, so this runs fast.
#
# 1. random search: measure B random configs, keep the best
# 2. model guided:  measure B/2 random configs, train the cost model on them,
#                   then measure the B/2 configs the model thinks are fastest
#
# Score = (best possible time) / (time of the config we found). 1.0 means we found the best.
# Usage: python3 tuner/compare.py --n 256
import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_model
import db


def ranks(values):
    order = np.argsort(values)
    r = np.empty(len(values))
    r[order] = np.arange(len(values))
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def random_search(rows, budget, rng):
    picked = rng.sample(rows, budget)
    return min(r["median_ms"] for r in picked)


def model_guided_search(rows, budget, rng, epochs):
    half = budget // 2
    train_rows = rng.sample(rows, half)
    train_ids = set(id(r) for r in train_rows)
    rest = [r for r in rows if id(r) not in train_ids]

    model = cost_model.train(train_rows, [r["median_ms"] for r in train_rows], epochs=epochs)
    predicted = cost_model.predict(model, rest)
    best_idx = np.argsort(predicted)[: budget - half]
    chosen = [rest[i] for i in best_idx]
    return min(r["median_ms"] for r in train_rows + chosen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    rows = db.load_all(db.connect(), args.n)
    if not rows:
        print("no data, run tuner/collect.py first")
        return
    optimum = min(r["median_ms"] for r in rows)
    worst = max(r["median_ms"] for r in rows)
    print(f"{len(rows)} configs, best {optimum:.3f} ms, worst {worst:.3f} ms")

    # how good is the model at ranking configs it has never seen?
    rng = random.Random(0)
    train_rows = rng.sample(rows, 100)
    train_ids = set(id(r) for r in train_rows)
    test_rows = [r for r in rows if id(r) not in train_ids]
    model = cost_model.train(train_rows, [r["median_ms"] for r in train_rows], epochs=args.epochs)
    pred = cost_model.predict(model, test_rows)
    corr = spearman(pred, [r["median_ms"] for r in test_rows])
    print(f"model trained on 100 configs, rank correlation on the other {len(test_rows)}: {corr:.3f}")

    print("\nbudget  random_search  model_guided   (average score over trials, 1.0 = best)")
    for budget in [10, 20, 40, 80]:
        rand_scores, model_scores = [], []
        for t in range(args.trials):
            rng = random.Random(t)
            rand_scores.append(optimum / random_search(rows, budget, rng))
            rng = random.Random(t)
            model_scores.append(optimum / model_guided_search(rows, budget, rng, args.epochs))
        print(f"{budget:5d}   {np.mean(rand_scores):12.3f}  {np.mean(model_scores):12.3f}")


if __name__ == "__main__":
    main()
