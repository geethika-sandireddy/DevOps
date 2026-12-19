# Walkthrough (my notes for explaining this project)

Read this top to bottom once. Each stage has the questions I should be ready for.

## Stage 0: the problem

C = A x B for n x n float matrices takes 2 * n^3 operations (n^3 multiplies and
n^3 adds). GFLOPS = 2 * n^3 / time. The simple triple loop (`src/gemm_naive.cpp`)
is correct but slow because of how it touches memory, not because of the maths.

**Q: Why is the naive loop slow?**
In the inner loop `B[k * n + j]` jumps `n` floats every step (down a column). The
arrays are stored by rows, so each step lands on a new cache line and the cache
keeps throwing lines away before they are used again. `tools/cache_sim.cpp` shows
this: the naive loop misses about half of its accesses in a simulated L1 cache.

## Stage 1: tiling (`src/gemm_tiled.cpp`)

Split i, j and k into blocks (tiles) of size ti, tj, tk and finish one block
before moving on. A tile of A, B and C is small enough to stay in L1/L2 cache, so
the same data is reused many times before it is evicted.

**Q: How do you pick the tile size?**
Roughly so that the three tiles fit in cache: (ti*tk + tk*tj + ti*tj) * 4 bytes
should be below the cache size (L1 is often 32 KB or 48 KB). But smaller is not
always faster: very small tiles add loop overhead. That is why the project
searches for the best size instead of guessing. (On the machine where I tested, tile 8
had the fewest simulated cache misses but was slower than tile 32. Check on your own.)

**Q: What if n is not a multiple of the tile size?**
`std::min` on the tile end handles the leftover edge. The tests use n = 100, 101,
129, 130 for this.

## Stage 2: loop order and unrolling

- order 0 (i, j, k): inner loop is a dot product, B is read down a column.
- order 1 (i, k, j): inner loop does `C[i][j] += a * B[k][j]` along a row, which
  reads memory in a straight line (good for the cache, and easy to vectorize).
- unroll: the inner loop does 1, 2, 4 or 8 steps per round. It is a C++ template
  (`template <int U>`) so the compiler knows U and can generate fixed code. A small
  loop at the end handles the leftovers.

**Q: Does unrolling always help?**
No. It reduces loop overhead but the compiler at -O2 already does some of it, and
too much unrolling can hurt the instruction cache and register use. The tuner
measures it instead of assuming.

## Stage 3: SIMD (`src/gemm_avx2.cpp`)

One AVX2 register holds 8 floats. `_mm256_fmadd_ps(a, b, c)` does `c = a*b + c` for
8 floats in one instruction (FMA = fused multiply add). I broadcast one value of A
across the register and multiply it with 8 neighbours from a row of B.

- `-mavx2 -mfma` is only used for this file (see Makefile).
- At run time `__builtin_cpu_supports("avx2")` is checked, so the program does not
  crash on a CPU without AVX2 and falls back to the scalar kernel.
- It uses unaligned loads (`loadu`) so the matrices do not need special alignment.

**Q: Why not just let the compiler auto-vectorize?**
It partly does (`scripts/inspect_asm.sh` shows the report), but at 16 byte vectors
for the generic kernel without -mavx2. The hand written kernel makes sure 8-wide
FMA is used.

**Q: What does the AVX2 kernel not do?**
It has no register blocking (it loads and stores C for every k) and no packing of
B, which real libraries use. So it will not reach the speed of OpenBLAS or MKL.
That is the next thing to try. Also `order` and `unroll` have no effect when
`simd = 1`.

## Stage 4: threads (`src/gemm_run.cpp`)

The rows of C are split into blocks (a multiple of ti), one block per
`std::thread`. Each thread writes only its own rows of C, and A and B are only
read, so no locks are needed.

**Q: Why split by rows of C?**
No two threads write the same memory, so there is no data race and no mutex.

**Q: Why might 8 threads not be 8x faster?**
Memory bandwidth, shared caches, thread start-up cost for small n, and on WSL /
laptops, power limits. Hyper-threads share a core's units, so they do not count
as full cores.

## Stage 5: benchmark and storage

`src/bench.cpp` runs the kernel `--repeats` times, reports **median** and min, and
checks the result against the naive kernel (`max_err`). Median is used because one
slow run (another process, CPU frequency change) should not decide the result.
`tuner/db.py` stores every measurement in SQLite, `scripts/report.py` queries it.

**Q: Why is there a max error and not exact equality?**
Floating point addition is not associative. Different loop orders add in a
different order, so results differ by tiny amounts (about 1e-5 here).

## Stage 6: the search and the cost model

There are 1024 configs per thread count (4 tile sizes for i, j, k, 2 orders,
4 unrolls, 2 simd), so a full grid is possible, but with bigger spaces (more
tile sizes, more kernels) measuring everything gets too slow. So:

1. measure some random configs,
2. train a small neural network (`tuner/cost_model.py`, 7 inputs -> 64 -> 64 -> 1)
   to predict time from the settings,
3. ask the model about every config and measure only the ones it likes best.

`tuner/compare.py` checks this fairly using the saved data: random search vs
model guided search with the same number of measurements. It also prints the rank
correlation of the model on configs it never saw.

**Q: Why predict log(time)?**
Times differ by more than 10x between the best and worst configs, so a plain squared
error would only care about the slowest configs. Log makes a 2x error count the same everywhere.

**Q: Why rank correlation and not accuracy?**
For tuning we only need the model to put good configs before bad ones, not predict
the exact time.

**Q: When does the model not help?**
With a very small budget (few measurements) random search can be as good or better,
because the model has too little data. The compare script shows this honestly for
different budgets.

**Q: Is the model valid on another machine or matrix size?**
No. It is trained on measurements from one machine at one n, so it has to be
re-trained for each.

## Stage 7: looking at the compiler output

`bash scripts/inspect_asm.sh` prints the vectorization report from g++ and the
`vfmadd` instructions in the AVX2 assembly. If clang is installed it also prints
LLVM's vectorization remarks.

## Limits (say these before the interviewer asks)

- Only square float32 matrices, row major.
- No register blocking, no packing, so far below BLAS.
- CPU only. No GPU version yet.
- Timing on WSL / a laptop is noisy, so differences of a few percent between
  configs are not meaningful.
