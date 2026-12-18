#include <algorithm>
#include <cstring>

#include "gemm.h"

// Inner loops written with an unroll factor U (known at compile time).
// The loop does U steps per round and a small loop finishes the leftovers.

// order 0: dot product over k
template <int U>
static float dot_unrolled(const float* a_row, const float* B, int n, int j, int k0, int k_end) {
    float sum = 0.0f;
    int k = k0;
    for (; k + U <= k_end; k += U) {
        for (int u = 0; u < U; u++) {
            sum += a_row[k + u] * B[(size_t)(k + u) * n + j];
        }
    }
    for (; k < k_end; k++) {
        sum += a_row[k] * B[(size_t)k * n + j];
    }
    return sum;
}

// order 1: C row += a * B row
template <int U>
static void axpy_unrolled(float a, const float* b_row, float* c_row, int j0, int j_end) {
    int j = j0;
    for (; j + U <= j_end; j += U) {
        for (int u = 0; u < U; u++) {
            c_row[j + u] += a * b_row[j + u];
        }
    }
    for (; j < j_end; j++) {
        c_row[j] += a * b_row[j];
    }
}

static float dot_dispatch(int unroll, const float* a_row, const float* B, int n, int j, int k0, int k_end) {
    switch (unroll) {
        case 2: return dot_unrolled<2>(a_row, B, n, j, k0, k_end);
        case 4: return dot_unrolled<4>(a_row, B, n, j, k0, k_end);
        case 8: return dot_unrolled<8>(a_row, B, n, j, k0, k_end);
        default: return dot_unrolled<1>(a_row, B, n, j, k0, k_end);
    }
}

static void axpy_dispatch(int unroll, float a, const float* b_row, float* c_row, int j0, int j_end) {
    switch (unroll) {
        case 2: axpy_unrolled<2>(a, b_row, c_row, j0, j_end); break;
        case 4: axpy_unrolled<4>(a, b_row, c_row, j0, j_end); break;
        case 8: axpy_unrolled<8>(a, b_row, c_row, j0, j_end); break;
        default: axpy_unrolled<1>(a, b_row, c_row, j0, j_end); break;
    }
}

// split the three loops into tiles. ti, tj, tk are the tile sizes for i, j, k.
// The tile loops go outside and the normal loops work inside one tile.
void gemm_tiled_rows(const float* A, const float* B, float* C, int n,
                     int i_begin, int i_end, const Config& cfg) {
    int ti = cfg.ti, tj = cfg.tj, tk = cfg.tk, order = cfg.order;

    // C is added to, so these rows have to start at zero
    memset(C + (size_t)i_begin * n, 0, sizeof(float) * (size_t)(i_end - i_begin) * n);

    for (int i0 = i_begin; i0 < i_end; i0 += ti) {
        for (int k0 = 0; k0 < n; k0 += tk) {
            for (int j0 = 0; j0 < n; j0 += tj) {
                int i_stop = std::min(i0 + ti, i_end);
                int k_end = std::min(k0 + tk, n);
                int j_end = std::min(j0 + tj, n);

                if (order == 0) {
                    // i, j, k
                    for (int i = i0; i < i_stop; i++) {
                        for (int j = j0; j < j_end; j++) {
                            float sum = dot_dispatch(cfg.unroll, A + (size_t)i * n, B, n, j, k0, k_end);
                            C[i * n + j] += sum;
                        }
                    }
                } else {
                    // i, k, j
                    for (int i = i0; i < i_stop; i++) {
                        for (int k = k0; k < k_end; k++) {
                            float a = A[i * n + k];
                            axpy_dispatch(cfg.unroll, a, B + (size_t)k * n, C + (size_t)i * n, j0, j_end);
                        }
                    }
                }
            }
        }
    }
}
