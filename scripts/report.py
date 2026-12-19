# Prints a summary of the saved measurements using plain SQL queries.
# Usage: python3 scripts/report.py --n 512
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tuner"))
import db


def show(conn, title, query, params):
    print(f"\n{title}")
    cur = conn.execute(query, params)
    names = [d[0] for d in cur.description]
    print("  " + " | ".join(names))
    for row in cur.fetchall():
        print("  " + " | ".join(str(round(v, 3)) if isinstance(v, float) else str(v) for v in row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=512)
    args = parser.parse_args()
    conn = db.connect()

    count = conn.execute("SELECT COUNT(*) FROM measurements WHERE n = ?", (args.n,)).fetchone()[0]
    print(f"{count} measurements for n = {args.n}")

    show(conn, "10 fastest configs",
         'SELECT ti, tj, tk, "order", unroll, simd, threads, median_ms, gflops '
         "FROM measurements WHERE n = ? ORDER BY median_ms LIMIT 10", (args.n,))

    show(conn, "average time with and without simd",
         "SELECT simd, COUNT(*) AS configs, AVG(median_ms) AS avg_ms, MIN(median_ms) AS best_ms "
         "FROM measurements WHERE n = ? GROUP BY simd", (args.n,))

    show(conn, "best time for each loop order",
         'SELECT "order", MIN(median_ms) AS best_ms, AVG(median_ms) AS avg_ms '
         'FROM measurements WHERE n = ? GROUP BY "order"', (args.n,))

    show(conn, "best time for each tile size of i",
         "SELECT ti, MIN(median_ms) AS best_ms, AVG(median_ms) AS avg_ms "
         "FROM measurements WHERE n = ? GROUP BY ti ORDER BY ti", (args.n,))

    show(conn, "best time for each unroll factor",
         "SELECT unroll, MIN(median_ms) AS best_ms, AVG(median_ms) AS avg_ms "
         "FROM measurements WHERE n = ? GROUP BY unroll ORDER BY unroll", (args.n,))


if __name__ == "__main__":
    main()
