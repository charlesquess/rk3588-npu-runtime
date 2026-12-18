# RK3588: timing an INT8 matrix product

`src/matmul.cpp` calls Rockchip's MatMul API directly. No model conversion
or `.rknn` file is needed. The question is how much time a row costs when
several rows share one call.

## Build on the board

Use `librknnrt.so` and matching `rknn_api.h` and `rknn_matmul_api.h` from
the [Rockchip SDK](https://github.com/airockchip/rknn-toolkit2/tree/master/rknpu2/runtime/Linux/librknn_api/include).
Tested on ARM64 Linux 6.1 with GCC 11.4 and RKNN Runtime 2.3.2.

```sh
g++ -O2 -std=c++17 src/matmul.cpp -I/path/to/rknn/include -lrknnrt -o matmul
./matmul
```

For CMake, pass `-DRKNN_INCLUDE_DIR=/path/to/rknn/include` and
`-DRKNN_LIB_DIR=/path/to/lib` when configuring. The `matmul` target is
enabled only when the MatMul header is present.

## Core 0, K = N = 512

The inputs are signed bytes in [-7, 7] with seed 42. The program binds
normal-layout buffers once, warms up 20 times and times 300 calls per shape.
Each sample includes `rknn_matmul_run` and an explicit output sync for CPU
access. Input filling, initial sync and CPU verification are outside the timer.

| M | p50 µs | p95 µs | p50 / M µs | Mismatched INT32 elements |
|---:|---:|---:|---:|---:|
| 1 | 51.62 | 65.03 | 51.62 | 0 |
| 8 | 107.03 | 141.73 | 13.38 | 0 |
| 32 | 272.67 | 308.54 | 8.52 | 0 |
| 128 | 939.32 | 942.23 | 7.34 | 0 |

From 32 to 128 rows, cost per row fell by about 14%, while the whole call
took 3.4 times as long. The last column compares every element of the final
output to a scalar CPU product. Clocks were not pinned. These are host timings
of a vendor primitive, not device-only timings or a custom NPU kernel.

## Model I/O comparison

`src/rknn_runtime_bench.cpp` accepts a local model. Use identical inputs
and core masks when comparing the two calls:

```sh
g++ -O2 -std=c++17 src/rknn_runtime_bench.cpp -I/path/to/rknn/include -lrknnrt -o probe
./probe --model model.rknn --mode copy --core auto --iters 500
./probe --model model.rknn --mode zero-copy --core auto --iters 500
```

`copy` submits input and retrieves/releases output on each iteration.
`zero-copy` reuses prefilled `rknn_set_io_mem` buffers. Neither path measures
fresh frame acquisition. Both time a checksum of the first output, which may
include padding in bound mode. Check the logical tensors separately for accuracy.
