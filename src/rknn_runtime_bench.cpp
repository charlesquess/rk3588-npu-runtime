#include "rknn_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string model_path;
  int iterations = 500;
  int warmup = 10;
  std::string mode = "copy";  // copy | zero-copy
  std::string core = "auto";  // auto | 0 | 1 | 2 | all
};

void check_rknn(int ret, const char* what) {
  if (ret != 0) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(ret));
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  const std::streamsize size = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (size > 0) f.read(reinterpret_cast<char*>(data.data()), size);
  if (!f && size > 0) throw std::runtime_error("read failed: " + path);
  return data;
}

double percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0;
  const double rank = (p / 100.0) * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(rank));
  const size_t hi = static_cast<size_t>(std::ceil(rank));
  if (lo == hi) return sorted[lo];
  const double t = rank - static_cast<double>(lo);
  return sorted[lo] * (1 - t) + sorted[hi] * t;
}

rknn_core_mask parse_core(const std::string& core) {
  if (core == "auto") return RKNN_NPU_CORE_AUTO;
  if (core == "0") return RKNN_NPU_CORE_0;
  if (core == "1") return RKNN_NPU_CORE_1;
  if (core == "2") return RKNN_NPU_CORE_2;
  if (core == "all") return RKNN_NPU_CORE_0_1_2;
  if (core == "all-platform") return RKNN_NPU_CORE_ALL;
  throw std::runtime_error("unknown --core value: " + core);
}

std::string type_name(rknn_tensor_type type) {
  switch (type) {
    case RKNN_TENSOR_FLOAT32: return "FP32";
    case RKNN_TENSOR_FLOAT16: return "FP16";
    case RKNN_TENSOR_INT8: return "INT8";
    case RKNN_TENSOR_UINT8: return "UINT8";
    case RKNN_TENSOR_INT16: return "INT16";
    case RKNN_TENSOR_UINT16: return "UINT16";
    case RKNN_TENSOR_INT32: return "INT32";
    case RKNN_TENSOR_UINT32: return "UINT32";
    case RKNN_TENSOR_BFLOAT16: return "BF16";
    default: return "TYPE_" + std::to_string(static_cast<int>(type));
  }
}

std::string fmt_name(rknn_tensor_format fmt) {
  switch (fmt) {
    case RKNN_TENSOR_NCHW: return "NCHW";
    case RKNN_TENSOR_NHWC: return "NHWC";
    case RKNN_TENSOR_NC1HWC2: return "NC1HWC2";
    case RKNN_TENSOR_UNDEFINED: return "UNDEFINED";
    default: return "FMT_" + std::to_string(static_cast<int>(fmt));
  }
}

uint64_t checksum(const void* data, size_t size) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < size; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

struct Summary {
  double avg_ms = 0;
  double p50_ms = 0;
  double p95_ms = 0;
  double p99_ms = 0;
  double max_ms = 0;
  double total_ms = 0;
  double fps = 0;
};

Summary summarize(const std::vector<double>& samples, double total_ms) {
  Summary s;
  if (samples.empty()) return s;
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  s.avg_ms = sum / static_cast<double>(samples.size());
  s.p50_ms = percentile(sorted, 50);
  s.p95_ms = percentile(sorted, 95);
  s.p99_ms = percentile(sorted, 99);
  s.max_ms = sorted.back();
  s.total_ms = total_ms;
  s.fps = total_ms > 0 ? (1000.0 * static_cast<double>(samples.size()) / total_ms) : 0.0;
  return s;
}

void print_summary(const std::string& label, const Summary& s, uint64_t out_hash) {
  std::cout << std::fixed << std::setprecision(3) << label
            << " avg_ms=" << s.avg_ms << " p50_ms=" << s.p50_ms
            << " p95_ms=" << s.p95_ms << " p99_ms=" << s.p99_ms
            << " max_ms=" << s.max_ms << " fps=" << s.fps
            << " out_hash=0x" << std::hex << out_hash << std::dec << '\n';
}

void run_copy_mode(rknn_context ctx, const std::vector<rknn_tensor_attr>& in_attrs,
                   const std::vector<rknn_tensor_attr>& out_attrs, const Options& o) {
  const uint32_t n_in = static_cast<uint32_t>(in_attrs.size());
  const uint32_t n_out = static_cast<uint32_t>(out_attrs.size());
  std::vector<std::vector<uint8_t>> in_buffers(n_in);
  std::vector<rknn_input> inputs(n_in);
  for (uint32_t i = 0; i < n_in; ++i) {
    const uint32_t bytes = in_attrs[i].size;
    in_buffers[i].assign(bytes, 0x11);
    std::memset(&inputs[i], 0, sizeof(rknn_input));
    inputs[i].index = i;
    inputs[i].buf = in_buffers[i].data();
    inputs[i].size = bytes;
    inputs[i].pass_through = 0;
    inputs[i].type = in_attrs[i].type;
    inputs[i].fmt = in_attrs[i].fmt;
  }
  std::vector<rknn_output> outputs(n_out);
  for (uint32_t i = 0; i < n_out; ++i) {
    std::memset(&outputs[i], 0, sizeof(rknn_output));
    outputs[i].index = i;
    outputs[i].want_float = 0;
    outputs[i].is_prealloc = 0;
  }

  uint64_t last_hash = 0;
  auto run_once = [&]() {
    check_rknn(rknn_inputs_set(ctx, n_in, inputs.data()), "rknn_inputs_set");
    check_rknn(rknn_run(ctx, nullptr), "rknn_run");
    check_rknn(rknn_outputs_get(ctx, n_out, outputs.data(), nullptr), "rknn_outputs_get");
    if (outputs[0].buf && outputs[0].size > 0) {
      last_hash = checksum(outputs[0].buf, outputs[0].size);
    }
    check_rknn(rknn_outputs_release(ctx, n_out, outputs.data()), "rknn_outputs_release");
  };

  for (int i = 0; i < o.warmup; ++i) run_once();
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(o.iterations));
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < o.iterations; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    run_once();
    samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  print_summary("[copy] ", summarize(samples, total_ms), last_hash);
}

void run_zero_copy_mode(rknn_context ctx, std::vector<rknn_tensor_attr> in_attrs,
                        std::vector<rknn_tensor_attr> out_attrs, const Options& o) {
  std::vector<rknn_tensor_mem*> in_mem(in_attrs.size(), nullptr);
  std::vector<rknn_tensor_mem*> out_mem(out_attrs.size(), nullptr);
  try {
    for (size_t i = 0; i < in_attrs.size(); ++i) {
      const uint32_t bytes = in_attrs[i].size_with_stride > in_attrs[i].size
                                 ? in_attrs[i].size_with_stride : in_attrs[i].size;
      in_mem[i] = rknn_create_mem(ctx, bytes);
      if (!in_mem[i]) throw std::runtime_error("rknn_create_mem input failed");
      std::memset(in_mem[i]->virt_addr, 0x11, in_mem[i]->size);
      in_attrs[i].pass_through = 0;
      check_rknn(rknn_set_io_mem(ctx, in_mem[i], &in_attrs[i]), "rknn_set_io_mem input");
    }
    for (size_t i = 0; i < out_attrs.size(); ++i) {
      const uint32_t bytes = out_attrs[i].size_with_stride > out_attrs[i].size
                                 ? out_attrs[i].size_with_stride : out_attrs[i].size;
      out_mem[i] = rknn_create_mem(ctx, bytes);
      if (!out_mem[i]) throw std::runtime_error("rknn_create_mem output failed");
      out_attrs[i].pass_through = 0;
      check_rknn(rknn_set_io_mem(ctx, out_mem[i], &out_attrs[i]), "rknn_set_io_mem output");
    }

    uint64_t last_hash = 0;
    auto run_once = [&]() {
      check_rknn(rknn_run(ctx, nullptr), "rknn_run");
      if (out_mem[0] && out_mem[0]->virt_addr && out_mem[0]->size > 0) {
        last_hash = checksum(out_mem[0]->virt_addr, out_mem[0]->size);
      }
    };
    for (int i = 0; i < o.warmup; ++i) run_once();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(o.iterations));
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < o.iterations; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      run_once();
      samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    print_summary("[zero-copy] ", summarize(samples, total_ms), last_hash);
    for (auto* m : out_mem) if (m) rknn_destroy_mem(ctx, m);
    for (auto* m : in_mem) if (m) rknn_destroy_mem(ctx, m);
  } catch (...) {
    for (auto* m : out_mem) if (m) rknn_destroy_mem(ctx, m);
    for (auto* m : in_mem) if (m) rknn_destroy_mem(ctx, m);
    throw;
  }
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--model") o.model_path = next();
    else if (arg == "--iters") o.iterations = std::stoi(next());
    else if (arg == "--warmup") o.warmup = std::stoi(next());
    else if (arg == "--mode") o.mode = next();
    else if (arg == "--core") o.core = next();
    else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: rknn_runtime_bench --model path [--mode copy|zero-copy] "
                   "[--core auto|0|1|2|all] [--iters N] [--warmup N]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  if (o.model_path.empty()) throw std::runtime_error("--model is required");
  if (o.iterations <= 0 || o.warmup < 0) throw std::runtime_error("invalid iterations/warmup");
  if (o.mode != "copy" && o.mode != "zero-copy") throw std::runtime_error("invalid --mode");
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse_args(argc, argv);
    const std::vector<uint8_t> model = read_file(o.model_path);
    rknn_context ctx = 0;
    check_rknn(rknn_init(&ctx, const_cast<uint8_t*>(model.data()),
                         static_cast<uint32_t>(model.size()), 0, nullptr), "rknn_init");
    const rknn_core_mask core_mask = parse_core(o.core);
    check_rknn(rknn_set_core_mask(ctx, core_mask), "rknn_set_core_mask");

    rknn_input_output_num io_num{};
    check_rknn(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)), "query io_num");
    std::cout << "model=" << o.model_path << " inputs=" << io_num.n_input
              << " outputs=" << io_num.n_output << " mode=" << o.mode
              << " core=" << o.core << '\n';

    std::vector<rknn_tensor_attr> in_attrs(io_num.n_input);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
      std::memset(&in_attrs[i], 0, sizeof(rknn_tensor_attr));
      in_attrs[i].index = i;
      check_rknn(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(rknn_tensor_attr)), "query input attr");
      std::cout << "input[" << i << "] dims=";
      for (uint32_t d = 0; d < in_attrs[i].n_dims; ++d) std::cout << (d ? "x" : "") << in_attrs[i].dims[d];
      std::cout << " fmt=" << fmt_name(in_attrs[i].fmt) << " type=" << type_name(in_attrs[i].type)
                << " size=" << in_attrs[i].size << " stride_size=" << in_attrs[i].size_with_stride << '\n';
    }
    std::vector<rknn_tensor_attr> out_attrs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      std::memset(&out_attrs[i], 0, sizeof(rknn_tensor_attr));
      out_attrs[i].index = i;
      check_rknn(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr)), "query output attr");
      std::cout << "output[" << i << "] dims=";
      for (uint32_t d = 0; d < out_attrs[i].n_dims; ++d) std::cout << (d ? "x" : "") << out_attrs[i].dims[d];
      std::cout << " fmt=" << fmt_name(out_attrs[i].fmt) << " type=" << type_name(out_attrs[i].type)
                << " size=" << out_attrs[i].size << " stride_size=" << out_attrs[i].size_with_stride << '\n';
    }

    if (o.mode == "copy") {
      run_copy_mode(ctx, in_attrs, out_attrs, o);
    } else {
      run_zero_copy_mode(ctx, in_attrs, out_attrs, o);
    }
    rknn_destroy(ctx);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "fatal: " << e.what() << '\n';
    return 1;
  }
}
