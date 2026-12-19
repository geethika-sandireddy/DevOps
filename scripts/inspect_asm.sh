#!/bin/bash
# Shows what the compiler did with the AVX2 kernel.
#  1. vectorization report: which loops the compiler turned into SIMD
#  2. assembly of the file, and a count of the vector instructions
# Usage: bash scripts/inspect_asm.sh
mkdir -p build

echo "== compiler report for the plain tiled kernel (-O3) =="
g++ -O3 -std=c++17 -fopt-info-vec-optimized -c src/gemm_tiled.cpp -o build/gemm_tiled_O3.o 2>&1 | head -20

echo
echo "== assembly of the AVX2 kernel =="
g++ -O2 -std=c++17 -mavx2 -mfma -S src/gemm_avx2.cpp -o build/gemm_avx2.s
echo "wrote build/gemm_avx2.s"
echo "vfmadd (fused multiply add) instructions: $(grep -c vfmadd build/gemm_avx2.s)"
echo "vmovups (vector loads/stores):            $(grep -c vmovups build/gemm_avx2.s)"
echo
echo "the inner loop (look for vfmadd231ps):"
grep -n -B6 -A4 vfmadd build/gemm_avx2.s | head -30

if command -v clang++ > /dev/null; then
    echo
    echo "== clang / LLVM vectorization remarks =="
    clang++ -O3 -std=c++17 -Rpass=loop-vectorize -c src/gemm_tiled.cpp -o build/gemm_tiled_clang.o 2>&1 | head -20
else
    echo
    echo "(clang++ not installed, skipping the LLVM report: sudo apt install clang)"
fi
