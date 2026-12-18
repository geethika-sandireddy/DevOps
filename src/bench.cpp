#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gemm.h"

// fill a matrix with small random numbers
static void fill_random(std::vector<float>& m, unsigned seed) {
    srand(seed);
    for (size_t i = 0; i < m.size(); i++) {
        m[i] = (float)(rand() % 2000) / 1000.0f - 1.0f;  // between -1 and 1
    }
}

// read n*n floats from a binary file (used by the python tests)
static bool read_matrix(const char* path, std::vector<float>& m) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    size_t got = fread(m.data(), sizeof(float), m.size(), f);
    fclose(f);
    return got == m.size();
}

static void write_matrix(const char* path, const std::vector<float>& m) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(m.data(), sizeof(float), m.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    int n = 256;
    int repeats = 5;
    int order = 1;
    int unroll = 1;
    int simd = 0;
    int threads = 1;
    int check = 1;
    const char* in_a = NULL;
    const char* in_b = NULL;
    const char* out_c = NULL;
    int ti = 0, tj = 0, tk = 0;  // 0 means use the naive version

    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--n") == 0 && a + 1 < argc) n = atoi(argv[++a]);
        else if (strcmp(argv[a], "--repeats") == 0 && a + 1 < argc) repeats = atoi(argv[++a]);
        else if (strcmp(argv[a], "--in") == 0 && a + 2 < argc) { in_a = argv[++a]; in_b = argv[++a]; }
        else if (strcmp(argv[a], "--out") == 0 && a + 1 < argc) out_c = argv[++a];
        else if (strcmp(argv[a], "--nocheck") == 0) check = 0;
        else if (strcmp(argv[a], "--order") == 0 && a + 1 < argc) order = atoi(argv[++a]);
        else if (strcmp(argv[a], "--unroll") == 0 && a + 1 < argc) unroll = atoi(argv[++a]);
        else if (strcmp(argv[a], "--simd") == 0 && a + 1 < argc) simd = atoi(argv[++a]);
        else if (strcmp(argv[a], "--threads") == 0 && a + 1 < argc) threads = atoi(argv[++a]);
        else if (strcmp(argv[a], "--ti") == 0 && a + 1 < argc) ti = atoi(argv[++a]);
        else if (strcmp(argv[a], "--tj") == 0 && a + 1 < argc) tj = atoi(argv[++a]);
        else if (strcmp(argv[a], "--tk") == 0 && a + 1 < argc) tk = atoi(argv[++a]);
    }

    Config cfg;
    cfg.ti = ti;
    cfg.tj = tj;
    cfg.tk = tk;
    cfg.order = order;
    cfg.unroll = unroll;
    cfg.simd = simd;
    cfg.threads = threads;

    std::vector<float> A(n * n), B(n * n), C(n * n);
    fill_random(A, 1);
    fill_random(B, 2);
    if (in_a) {
        if (!read_matrix(in_a, A) || !read_matrix(in_b, B)) {
            fprintf(stderr, "could not read input matrices\n");
            return 1;
        }
    }

    std::vector<double> times;
    for (int r = 0; r < repeats; r++) {
        auto start = std::chrono::steady_clock::now();
        if (ti == 0) gemm_naive(A.data(), B.data(), C.data(), n);
        else gemm_run(A.data(), B.data(), C.data(), n, cfg);
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times.push_back(ms);
    }

    // check the answer against the naive version so a fast but wrong kernel is caught
    double max_err = 0.0;
    if (check) {
        std::vector<float> ref(n * n);
        gemm_naive(A.data(), B.data(), ref.data(), n);
        for (int i = 0; i < n * n; i++) {
            double diff = fabs((double)ref[i] - (double)C[i]);
            if (diff > max_err) max_err = diff;
        }
    }

    if (out_c) write_matrix(out_c, C);

    std::sort(times.begin(), times.end());
    double median = times[times.size() / 2];
    double gflops = 2.0 * n * n * n / (median * 1e6);

    printf("n,ti,tj,tk,order,unroll,simd,threads,median_ms,min_ms,gflops,max_err\n");
    printf("%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.6f\n", n, ti, tj, tk, order, unroll, simd, threads,
           median, times[0], gflops, max_err);
    return 0;
}
