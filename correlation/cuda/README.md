# HPC Assignment 2

Authors: Mattia Massarenti, Elia Martinelli, Eddie Tchebe Djeumen

## Usage

From the `correlation/cuda` directory, compile and run one of the three versions:

```bash
make FILE_V=<n> clean all run

```

`FILE_V` selects the CUDA version to build and run: `n` can be `1`, `2`, `3` or `4` (`cuda-v1` to `cuda-v4`).

Add the `profile` option to the command to obtain a report file with the profiling data (timers, `perf`, `nvprof` summary, GPU trace and metrics).

### Correctness check

Define the `CHECK` macro at compile time: the program then writes the correlation matrix to `output.txt` in its own directory. Compare it with the precomputed reference in the `correlation` directory:

```bash
diff output.txt ../reference.txt

```

## Analysis

All times refer to the standard dataset (N = M = 1000) unless stated otherwise. The total time is measured with `perf` (10 runs) and includes the loading of the CUDA runtime (about 0.1 s).

| Version | Total (perf) | Without runtime loading | Kernels only |
|---|---|---|---|
| CPU sequential | 4924 ms | – | – |
| cuda-v1 | 386 ms | 286 ms | 262 ms |
| cuda-v2 | 277 ms | 180 ms | 156 ms |
| cuda-v3 | 277 ms | 177 ms | 153 ms |
| cuda-v4 | 213 ms | 105 ms | 81 ms |

- **cuda-v1** (first port): one thread per column for means and standard deviations, one thread per element for normalization and correlation matrix; best block sizes 512 (1D) and (32, 16) (2D). Accesses are already coalesced, but warps are stalled on data requests (92–93%). `computeSymmat` takes 97% of the GPU time. 12.7× faster than the CPU.
- **cuda-v2** (`__restrict__` on every kernel pointer): without possible aliasing, the compiler keeps partial sums in registers instead of storing and reloading them from global memory. Kernel time −40%; data-request stalls in `computeSymmat` drop from 92% to 4%.
- **cuda-v3** (pinned host memory and pitched device memory): transfers become 3–6× faster (share of GPU time from 3.2% to 0.7%), but they were a small part of the total, so the end-to-end time does not change. The pitched allocation has almost no effect because accesses were already coalesced.
- **cuda-v4** (exploiting symmetry): the correlation matrix is symmetric, so `computeCorrelation` computes only the lower triangle and the diagonal, and `fillSymmat` copies it into the upper triangle. Kernel time is halved (153 → 81 ms); `fillSymmat` reads by column (load efficiency 12.5%) but takes only 1.2% of the GPU time.

Final version against the sequential CPU program (`perf`):

| Dataset | CPU sequential | cuda-v4 | Speedup |
|---|---|---|---|
| Standard (N = 1000) | 4.92 s | 0.22 s | 22.7× |
| Large (N = 2000) | 42.84 s | 0.90 s | 47.7× |
| Extralarge (N = 4000) | 451.68 s | 9.08 s | 49.8× |

The speedup grows with N because the CUDA runtime loading is a constant cost: about half of the total on the standard dataset, about 1% on the extralarge one.