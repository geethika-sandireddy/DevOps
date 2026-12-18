#include <algorithm>
#include <cstring>

#include "gemm.h"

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
                            float sum = 0.0f;
                            for (int k = k0; k < k_end; k++) {
                                sum += A[i * n + k] * B[k * n + j];
                            }
                            C[i * n + j] += sum;
                        }
                    }
                } else {
                    // i, k, j
                    for (int i = i0; i < i_stop; i++) {
                        for (int k = k0; k < k_end; k++) {
                            float a = A[i * n + k];
                            for (int j = j0; j < j_end; j++) {
                                C[i * n + j] += a * B[k * n + j];
                            }
                        }
                    }
                }
            }
        }
    }
}
