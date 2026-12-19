# gemm-lab

I wanted to understand why matrix multiplication (GEMM) can be 10x or more faster
than the simple triple loop on the same CPU, and whether a program can find the
fast settings by itself. So this project has two parts:

1. **A C++ matmul kernel with settings** I can change: tile sizes, loop order,
   unroll factor, AVX2 SIMD on/off and number of threads.
2. **A tuner in Python** that measures settings on my machine, stores the times in
   SQLite, trains a small PyTorch model to predict the run time from the settings,
   and uses it to find a fast config while measuring only a small part of all configs.

## Folder layout

```
src/        C++ kernels (naive, tiled, AVX2, threads) and the bench program
tools/      cache_sim.cpp: small L1 cache simulator
tuner/      space.py, measure.py, db.py (sqlite), collect.py, cost_model.py,
            compare.py, tune.py
scripts/    report.py (sql summary), inspect_asm.sh (compiler output / assembly)
tests/      pytest: every kernel setting is checked against numpy
```

## How to run (Linux or WSL)

```
sudo apt install build-essential python3-pip
pip install -r requirements.txt
make                 # builds build/bench and build/cache_sim
make test            # checks all kernels against numpy

./build/bench --n 512 --ti 32 --tj 64 --tk 32 --order 1 --unroll 2 --simd 1 --threads 4

python3 tuner/collect.py --n 512     # time every config, save to results/results.db
python3 tuner/compare.py --n 512     # random search vs model guided search
python3 tuner/tune.py --n 512        # the tuner: measure few, predict the rest
python3 scripts/report.py --n 512    # sql summary of everything measured
bash scripts/inspect_asm.sh          # what the compiler did with the loops
./build/cache_sim 256 32 32 32 1     # simulated cache misses for one setting
```

`make tune` runs the four python steps one after the other.

## What each setting does

| setting | meaning |
|---|---|
| ti, tj, tk | tile sizes, so a block of A, B and C stays in the cache |
| order | 0: inner loops i,j,k (dot product), 1: inner loops i,k,j (walks along rows) |
| unroll | 1, 2, 4 or 8 steps per loop iteration (scalar kernel only) |
| simd | 1: AVX2 + FMA kernel, 8 floats per instruction |
| threads | rows of C are split between threads |

The AVX2 kernel always uses the i,k,j loop order and its own inner loop, so `order`
and `unroll` do nothing when `simd = 1`.

## Notes

- Timings depend a lot on the machine. On WSL they are a bit noisy, so every config
  is run several times and the **median** is used.
- `results/` is not in git. Run the steps above on your own computer to get your numbers.
- The tests check correctness (max error against numpy), not speed.

See `WALKTHROUGH.md` for a plain explanation of every stage.
