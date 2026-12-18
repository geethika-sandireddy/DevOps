CXX = g++
CXXFLAGS = -O2 -std=c++17 -Wall -pthread

SRC = src/gemm_naive.cpp src/gemm_tiled.cpp src/gemm_run.cpp src/bench.cpp

all: build/bench

build/bench: $(SRC) src/gemm.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o build/bench

clean:
	rm -rf build
