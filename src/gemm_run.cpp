#include "gemm.h"

// picks which kernel to use for the given settings
void gemm_run(const float* A, const float* B, float* C, int n, const Config& cfg) {
    gemm_tiled_rows(A, B, C, n, 0, n, cfg);
}
