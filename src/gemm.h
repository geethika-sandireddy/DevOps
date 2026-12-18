#ifndef GEMM_H
#define GEMM_H

// All matrices are n x n, float, row major: element (i, j) is m[i * n + j]
// C = A * B

// the settings the tuner can change
struct Config {
    int ti = 32;     // tile size for i
    int tj = 32;     // tile size for j
    int tk = 32;     // tile size for k
    int order = 1;   // 0: inner loops i,j,k   1: inner loops i,k,j
    int unroll = 1;  // how many j (or k) steps one loop iteration does: 1, 2, 4 or 8
    int simd = 0;    // 1: use the AVX2 kernel (if the cpu has it)
    int threads = 1; // how many threads share the rows of C
};

void gemm_naive(const float* A, const float* B, float* C, int n);

// computes rows i_begin .. i_end-1 of C using tiles
void gemm_tiled_rows(const float* A, const float* B, float* C, int n,
                     int i_begin, int i_end, const Config& cfg);

// AVX2 version of the same thing (only call if cpu_has_avx2())
void gemm_avx2_rows(const float* A, const float* B, float* C, int n,
                    int i_begin, int i_end, const Config& cfg);

bool cpu_has_avx2();

// main entry point: runs the kernel with the given settings
void gemm_run(const float* A, const float* B, float* C, int n, const Config& cfg);

#endif
