CXX = g++
CXXFLAGS = -O2 -std=c++17 -Wall -pthread

SRC = src/gemm_naive.cpp src/gemm_tiled.cpp src/gemm_run.cpp src/bench.cpp
# the AVX2 file needs its own flags
AVX_OBJ = build/gemm_avx2.o

all: build/bench build/cache_sim

build/gemm_avx2.o: src/gemm_avx2.cpp src/gemm.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -mavx2 -mfma -c src/gemm_avx2.cpp -o $(AVX_OBJ)

build/bench: $(SRC) $(AVX_OBJ) src/gemm.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) $(AVX_OBJ) -o build/bench

clean:
	rm -rf build

build/cache_sim: tools/cache_sim.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) tools/cache_sim.cpp -o build/cache_sim
