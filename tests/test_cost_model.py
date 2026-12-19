# Small checks for the cost model and the sqlite helper.
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tuner"))

import db


def test_db_save_and_load(tmp_path):
    conn = db.connect(tmp_path / "test.db")
    cfg = {"ti": 32, "tj": 32, "tk": 32, "order": 1, "unroll": 2, "simd": 1, "threads": 1}
    db.save(conn, 128, cfg, {"median_ms": 1.5, "min_ms": 1.4, "gflops": 3.0})
    # saving the same config again should replace it, not add a second row
    db.save(conn, 128, cfg, {"median_ms": 1.2, "min_ms": 1.1, "gflops": 3.5})
    rows = db.load_all(conn, 128)
    assert len(rows) == 1
    assert rows[0]["median_ms"] == 1.2


def test_cost_model_learns_a_simple_rule():
    pytest.importorskip("torch")
    import cost_model

    # fake data: simd configs are 4x faster. The model should learn that.
    configs, times = [], []
    for ti in [16, 32, 64, 128]:
        for simd in [0, 1]:
            for unroll in [1, 2, 4, 8]:
                cfg = {"ti": ti, "tj": 32, "tk": 32, "order": 1,
                       "unroll": unroll, "simd": simd, "threads": 1}
                configs.append(cfg)
                times.append(1.0 if simd else 4.0)

    model = cost_model.train(configs, times, epochs=300)
    pred = cost_model.predict(model, configs)
    simd_pred = [p for c, p in zip(configs, pred) if c["simd"] == 1]
    plain_pred = [p for c, p in zip(configs, pred) if c["simd"] == 0]
    assert max(simd_pred) < min(plain_pred)
