# RK3588 / RKNN NPU Runtime Probe

Small C++17 RKNN Runtime C API project for comparing I/O and core selection on RK3588:

- `rknn_init` + `rknn_query` for input/output tensor attribute discovery
- `rknn_set_core_mask` for NPU core selection (`0`, `1`, `2`, `all`)
- Two I/O paths:
  - **copy path**: `rknn_inputs_set` / `rknn_run` / `rknn_outputs_get` / `rknn_outputs_release`
  - **zero-copy path**: `rknn_create_mem` + `rknn_set_io_mem` with pre-allocated NPU I/O buffers, then `rknn_run`
- First-output checksum for manual comparisons (padding may differ)
- Host-side `std::chrono` latency sampling (avg/p50/p95/p99/max/FPS)

> Personal runtime probe. The RKNN model used during local validation is a private asset and is **not** included in this repository; bring your own licensed `.rknn` model.

## Files

- `src/rknn_runtime_bench.cpp` — single-file runtime probe/benchmark
- `CMakeLists.txt` — optional CMake build (board can also compile directly with `g++`)

## Build & run on RK3588

Tested on `ok3588`: RK3588, Ubuntu 22.04.5 aarch64, Linux 6.1.84, 16 GB RAM, GCC 11.4, RKNN Runtime 2.3.2 (`/usr/lib/librknnrt.so`, matching `rknn_api.h`).

Direct build on board:

```bash
g++ -O2 -std=c++17 src/rknn_runtime_bench.cpp \
  -I/path/to/rknn/include -lrknnrt -o rknn_runtime_bench

./rknn_runtime_bench --model /path/to/model.rknn --iters 500 --mode copy --core auto
./rknn_runtime_bench --model /path/to/model.rknn --iters 500 --mode zero-copy --core auto
./rknn_runtime_bench --model /path/to/model.rknn --iters 500 --mode zero-copy --core 0
```

or with CMake:

```bash
cmake -S . -B build -DRKNN_INCLUDE_DIR=/path/to/rknn/include
cmake --build build -j
```


## Measurement scope

Use the same model and input for each run. The bound I/O path reuses a prefilled input. Times include host calls and the first-output checksum; they do not isolate device compute. Compare logical tensor values separately when validating accuracy.
