#include "gemm.h"

bool cpu_has_avx2() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// picks which kernel to use for the given settings
void gemm_run(const float* A, const float* B, float* C, int n, const Config& cfg) {
    if (cfg.simd && cpu_has_avx2()) {
        gemm_avx2_rows(A, B, C, n, 0, n, cfg);
    } else {
        gemm_tiled_rows(A, B, C, n, 0, n, cfg);
    }
}
