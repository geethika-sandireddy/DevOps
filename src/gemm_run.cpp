#include <algorithm>
#include <thread>
#include <vector>

#include "gemm.h"

bool cpu_has_avx2() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// compute rows i_begin .. i_end-1 with the kernel the settings ask for
static void run_rows(const float* A, const float* B, float* C, int n,
                     int i_begin, int i_end, const Config& cfg) {
    if (cfg.simd && cpu_has_avx2()) {
        gemm_avx2_rows(A, B, C, n, i_begin, i_end, cfg);
    } else {
        gemm_tiled_rows(A, B, C, n, i_begin, i_end, cfg);
    }
}

// picks which kernel to use for the given settings.
// With more than one thread, every thread gets its own block of rows of C,
// so no two threads write the same memory.
void gemm_run(const float* A, const float* B, float* C, int n, const Config& cfg) {
    int threads = std::max(1, cfg.threads);
    if (threads == 1) {
        run_rows(A, B, C, n, 0, n, cfg);
        return;
    }

    // rows per thread, rounded up to a multiple of the i tile size
    int rows = (n + threads - 1) / threads;
    rows = ((rows + cfg.ti - 1) / cfg.ti) * cfg.ti;

    std::vector<std::thread> workers;
    for (int begin = 0; begin < n; begin += rows) {
        int end = std::min(begin + rows, n);
        workers.push_back(std::thread(run_rows, A, B, C, n, begin, end, std::cref(cfg)));
    }
    for (size_t t = 0; t < workers.size(); t++) {
        workers[t].join();
    }
}
