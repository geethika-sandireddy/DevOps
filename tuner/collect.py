# Tries every config in the search space and stores the timings.
# Usage: python3 tuner/collect.py --n 256 [--limit 500]
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db
import measure
import space


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="only measure this many random configs")
    args = parser.parse_args()

    configs = space.all_configs()
    if args.limit:
        random.seed(0)
        configs = random.sample(configs, min(args.limit, len(configs)))

    conn = db.connect()
    start = time.time()
    for count, cfg in enumerate(configs, 1):
        result = measure.measure(args.n, cfg, args.repeats)
        db.save(conn, args.n, cfg, result)
        if count % 100 == 0:
            conn.commit()
            print(f"{count}/{len(configs)} done, {time.time() - start:.0f}s")
    conn.commit()
    print("finished", len(configs), "configs")


if __name__ == "__main__":
    main()
