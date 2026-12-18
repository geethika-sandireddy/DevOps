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

int main(int argc, char** argv) {
    int n = 256;
    int repeats = 5;
    int order = 1;
    int ti = 0, tj = 0, tk = 0;  // 0 means use the naive version

    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--n") == 0 && a + 1 < argc) n = atoi(argv[++a]);
        else if (strcmp(argv[a], "--repeats") == 0 && a + 1 < argc) repeats = atoi(argv[++a]);
        else if (strcmp(argv[a], "--order") == 0 && a + 1 < argc) order = atoi(argv[++a]);
        else if (strcmp(argv[a], "--ti") == 0 && a + 1 < argc) ti = atoi(argv[++a]);
        else if (strcmp(argv[a], "--tj") == 0 && a + 1 < argc) tj = atoi(argv[++a]);
        else if (strcmp(argv[a], "--tk") == 0 && a + 1 < argc) tk = atoi(argv[++a]);
    }

    std::vector<float> A(n * n), B(n * n), C(n * n);
    fill_random(A, 1);
    fill_random(B, 2);

    std::vector<double> times;
    for (int r = 0; r < repeats; r++) {
        auto start = std::chrono::steady_clock::now();
        if (ti == 0) gemm_naive(A.data(), B.data(), C.data(), n);
        else gemm_tiled(A.data(), B.data(), C.data(), n, ti, tj, tk, order);
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times.push_back(ms);
    }

    std::sort(times.begin(), times.end());
    double median = times[times.size() / 2];
    double gflops = 2.0 * n * n * n / (median * 1e6);

    printf("n,median_ms,min_ms,gflops\n");
    printf("%d,%.3f,%.3f,%.3f\n", n, median, times[0], gflops);
    return 0;
}
