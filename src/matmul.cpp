#include "rknn_matmul_api.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(int status, const char* op) {
  if (status) throw std::runtime_error(std::string(op) + ": " + std::to_string(status));
}

struct Matmul {
  rknn_matmul_ctx ctx{};
  rknn_matmul_io_attr io{};
  explicit Matmul(rknn_matmul_info& info) {
    check(rknn_matmul_create(&ctx, &info, &io), "create");
  }
  Matmul(const Matmul&) = delete;
  ~Matmul() { rknn_matmul_destroy(ctx); }
};

struct Buffer {
  rknn_matmul_ctx ctx;
  rknn_tensor_mem* mem;
  Buffer(Matmul& mm, const rknn_matmul_tensor_attr& attr, size_t bytes)
      : ctx(mm.ctx), mem(nullptr) {
    if (attr.size != bytes) throw std::runtime_error("expected contiguous normal layout");
    mem = rknn_create_mem(ctx, attr.size);
    if (!mem) throw std::runtime_error("create_mem failed");
  }
  Buffer(const Buffer&) = delete;
  ~Buffer() {
    if (mem) rknn_destroy_mem(ctx, mem);
  }
  void bind(rknn_matmul_tensor_attr& attr) {
    check(rknn_matmul_set_io_mem(ctx, mem, &attr), "bind");
  }
};

void measure(int rows) {
  constexpr int k = 512, n = 512;
  rknn_matmul_info info{};
  info.M = rows;
  info.K = k;
  info.N = n;
  info.type = RKNN_INT8_MM_INT8_TO_INT32;
  Matmul mm(info);
  check(rknn_matmul_set_core_mask(mm.ctx, RKNN_NPU_CORE_0), "core 0");
  Buffer a(mm, mm.io.A, rows*k), b(mm, mm.io.B, k*n), c(mm, mm.io.C, rows*n*4);
  auto x = static_cast<int8_t*>(a.mem->virt_addr);
  auto y = static_cast<int8_t*>(b.mem->virt_addr);
  auto z = static_cast<int32_t*>(c.mem->virt_addr);
  if (!x || !y || !z) throw std::runtime_error("matmul buffer has no CPU mapping");
  std::mt19937 rng(42);
  for (int i = 0; i < rows*k; ++i) x[i] = int(rng()%15) - 7;
  for (int i = 0; i < k*n; ++i) y[i] = int(rng()%15) - 7;
  check(rknn_mem_sync(mm.ctx, a.mem, RKNN_MEMORY_SYNC_TO_DEVICE), "sync A");
  check(rknn_mem_sync(mm.ctx, b.mem, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B");
  a.bind(mm.io.A);
  b.bind(mm.io.B);
  c.bind(mm.io.C);
  auto run = [&] {
    check(rknn_matmul_run(mm.ctx), "matmul");
    check(rknn_mem_sync(mm.ctx, c.mem, RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C");
  };
  for (int i = 0; i < 20; ++i) run();
  using Clock = std::chrono::steady_clock;
  std::vector<double> us(300);
  for (auto& sample : us) {
    auto start = Clock::now();
    run();
    sample = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
  }
  int errors = 0;
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < n; ++j) {
      int32_t sum = 0;
      for (int p = 0; p < k; ++p) sum += x[i*k+p]*y[p*n+j];
      errors += sum != z[i*n+j];
    }
  }
  std::sort(us.begin(), us.end());
  std::cout << "M=" << rows << " K=" << k << " N=" << n << " errors=" << errors
            << " p50_us=" << us[149] << " p95_us=" << us[284]
            << " us_per_row=" << us[149]/rows << '\n';
  if (errors) throw std::runtime_error("INT32 mismatch");
}
}

int main() try {
  for (int m : {1, 8, 32, 128}) measure(m);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
