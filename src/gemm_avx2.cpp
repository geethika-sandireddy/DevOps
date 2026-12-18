// AVX2 + FMA version. This file is compiled with -mavx2 -mfma (see Makefile).
// One AVX2 register holds 8 floats, so we do 8 columns of C at once.
#include <immintrin.h>

#include <algorithm>
#include <cstring>

#include "gemm.h"

void gemm_avx2_rows(const float* A, const float* B, float* C, int n,
                    int i_begin, int i_end, const Config& cfg) {
    int ti = cfg.ti, tj = cfg.tj, tk = cfg.tk;

    memset(C + (size_t)i_begin * n, 0, sizeof(float) * (size_t)(i_end - i_begin) * n);

    for (int i0 = i_begin; i0 < i_end; i0 += ti) {
        for (int k0 = 0; k0 < n; k0 += tk) {
            for (int j0 = 0; j0 < n; j0 += tj) {
                int i_stop = std::min(i0 + ti, i_end);
                int k_end = std::min(k0 + tk, n);
                int j_end = std::min(j0 + tj, n);

                for (int i = i0; i < i_stop; i++) {
                    for (int k = k0; k < k_end; k++) {
                        float a = A[(size_t)i * n + k];
                        __m256 a_vec = _mm256_set1_ps(a);  // a copied 8 times

                        int j = j0;
                        // 8 columns at a time
                        for (; j + 8 <= j_end; j += 8) {
                            __m256 b_vec = _mm256_loadu_ps(B + (size_t)k * n + j);
                            __m256 c_vec = _mm256_loadu_ps(C + (size_t)i * n + j);
                            c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec);  // c += a * b
                            _mm256_storeu_ps(C + (size_t)i * n + j, c_vec);
                        }
                        // the last few columns one by one
                        for (; j < j_end; j++) {
                            C[(size_t)i * n + j] += a * B[(size_t)k * n + j];
                        }
                    }
                }
            }
        }
    }
}
