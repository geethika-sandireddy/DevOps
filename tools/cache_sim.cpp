// A tiny cache simulator. It replays the memory accesses of the scalar kernels
// and counts how many go to a simulated L1 data cache and how many miss.
//   32 KB cache, 8 ways, 64 byte lines, LRU replacement (like many CPUs' L1)
//
// Usage: ./build/cache_sim n ti tj tk order
//   ti = 0 means the naive triple loop
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

const int LINE = 64;
const int WAYS = 8;
const int CACHE_BYTES = 32 * 1024;
const int SETS = CACHE_BYTES / (LINE * WAYS);

struct Cache {
    // for every set: the tags of the lines it holds, most recently used first
    std::vector<std::vector<uint64_t>> sets;
    long long accesses = 0;
    long long misses = 0;

    Cache() : sets(SETS) {}

    void access(uint64_t addr) {
        accesses++;
        uint64_t line = addr / LINE;
        int set = line % SETS;
        std::vector<uint64_t>& s = sets[set];

        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == line) {
                // hit: move it to the front
                s.erase(s.begin() + i);
                s.insert(s.begin(), line);
                return;
            }
        }
        // miss: put the line at the front, drop the oldest if the set is full
        misses++;
        s.insert(s.begin(), line);
        if ((int)s.size() > WAYS) s.pop_back();
    }
};

// fake addresses: A, B and C are three separate arrays
uint64_t addr_A(int n, int i, int j) { return 0x10000000ull + 4ull * (i * (uint64_t)n + j); }
uint64_t addr_B(int n, int i, int j) { return 0x20000000ull + 4ull * (i * (uint64_t)n + j); }
uint64_t addr_C(int n, int i, int j) { return 0x30000000ull + 4ull * (i * (uint64_t)n + j); }

int main(int argc, char** argv) {
    if (argc < 6) {
        printf("usage: %s n ti tj tk order\n", argv[0]);
        return 1;
    }
    int n = atoi(argv[1]);
    int ti = atoi(argv[2]), tj = atoi(argv[3]), tk = atoi(argv[4]);
    int order = atoi(argv[5]);

    Cache cache;

    if (ti == 0) {
        // naive: i, j, k
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    cache.access(addr_A(n, i, k));
                    cache.access(addr_B(n, k, j));
                }
                cache.access(addr_C(n, i, j));
            }
    } else {
        for (int i0 = 0; i0 < n; i0 += ti)
            for (int k0 = 0; k0 < n; k0 += tk)
                for (int j0 = 0; j0 < n; j0 += tj) {
                    int i_end = std::min(i0 + ti, n);
                    int k_end = std::min(k0 + tk, n);
                    int j_end = std::min(j0 + tj, n);
                    if (order == 0) {
                        for (int i = i0; i < i_end; i++)
                            for (int j = j0; j < j_end; j++) {
                                for (int k = k0; k < k_end; k++) {
                                    cache.access(addr_A(n, i, k));
                                    cache.access(addr_B(n, k, j));
                                }
                                cache.access(addr_C(n, i, j));
                            }
                    } else {
                        for (int i = i0; i < i_end; i++)
                            for (int k = k0; k < k_end; k++) {
                                cache.access(addr_A(n, i, k));
                                for (int j = j0; j < j_end; j++) {
                                    cache.access(addr_B(n, k, j));
                                    cache.access(addr_C(n, i, j));
                                }
                            }
                    }
                }
    }

    printf("n=%d ti=%d tj=%d tk=%d order=%d  accesses=%lld misses=%lld miss_rate=%.2f%%\n",
           n, ti, tj, tk, order, cache.accesses, cache.misses,
           100.0 * cache.misses / cache.accesses);
    return 0;
}
