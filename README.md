# Fast-DQLCT

**Quaternion signal processing, built from the math up.**

Fast-DQLCT is a C++23 pipeline for transforming and denoising signals, with applications ranging from speech to estimating arrival-time differences in noisy sonic booms. It encodes paired signals as quaternions, adapts the transform to the signal, and takes the result all the way back to a reconstructed waveform.

The fun part: the fast discrete quaternion linear canonical transform uses a Bluestein decomposition to turn the direct **O(N²)** computation into **O(N log N)** convolutions. Under the hood, there's a custom radix-2 FFT, two-real-signal packing, precomputed chirps and twiddles, reusable per-thread buffers, SIMD-friendly data, and OpenMP frame parallelism. A lot of care went into making the math and the machine work together.

## The pipeline

```text
noisy signals → quaternion encoding → adaptive DQLCT → denoising → reconstruction
                                                                    ↓
                                                        arrival-time estimation
```

The sonic boom experiments include N-waves and chirps, white and structured noise, and comparisons with wavelet and other baselines. There are speech processing and transform benchmarking paths too.

## Try it

Requires CMake 3.20+ and a C++23 compiler. OpenMP is optional.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure

./build/dqlct_hpc --quick --threads 4
./build/dqlct_hpc --benchmark --frame-length 512
./build/sonic_boom verify
```

Run `./build/dqlct_hpc --help` for audio input and transform options. The release build uses `-march=native`, so build on the machine where you plan to run it.

## Kept honest

The fast transform is checked against a direct Hamilton-sum reference, including non-power-of-two reconstruction. The numerical checks also cover delay estimation, chirps, and sensor exchange. Independent reference tests compare the wavelet implementations against DTCWT and PyWavelets.

Performance depends on your machine and workload; run the benchmark locally to see it for yourself.
