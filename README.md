# gemm-lab

A small project where I try to make matrix multiplication (GEMM) fast on my own
CPU, and then let a program search for the fastest settings by itself.

Plan (I am doing it in stages):

1. C++ matmul kernel with settings I can change (tile size, loop order, ...)
2. benchmark program + results stored in SQLite
3. search for the best settings
4. train a small PyTorch model that predicts the run time from the settings
5. look at the compiler output / assembly to see why the best one is fast

More notes will be added as I go.
