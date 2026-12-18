#ifndef GEMM_H
#define GEMM_H

// All matrices are n x n, float, row major: element (i, j) is m[i * n + j]
// C = A * B

void gemm_naive(const float* A, const float* B, float* C, int n);

#endif
