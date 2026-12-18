# Saves measurements in a SQLite file so we can look at them later with SQL.
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "results" / "results.db"

COLUMNS = ["n", "ti", "tj", "tk", "order", "unroll", "simd", "threads",
           "median_ms", "min_ms", "gflops"]


def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            n INTEGER, ti INTEGER, tj INTEGER, tk INTEGER,
            "order" INTEGER, unroll INTEGER, simd INTEGER, threads INTEGER,
            median_ms REAL, min_ms REAL, gflops REAL,
            UNIQUE (n, ti, tj, tk, "order", unroll, simd, threads)
        )
    """)
    return conn


def save(conn, n, cfg, result):
    conn.execute(
        'INSERT OR REPLACE INTO measurements (n, ti, tj, tk, "order", unroll, simd, threads, '
        "median_ms, min_ms, gflops) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (n, cfg["ti"], cfg["tj"], cfg["tk"], cfg["order"], cfg["unroll"],
         cfg["simd"], cfg["threads"], result["median_ms"], result["min_ms"],
         result["gflops"]))


def load_all(conn, n):
    """all measurements for one matrix size as a list of dicts"""
    cur = conn.execute(
        'SELECT ti, tj, tk, "order", unroll, simd, threads, median_ms, gflops '
        "FROM measurements WHERE n = ?", (n,))
    names = ["ti", "tj", "tk", "order", "unroll", "simd", "threads", "median_ms", "gflops"]
    return [dict(zip(names, row)) for row in cur.fetchall()]
