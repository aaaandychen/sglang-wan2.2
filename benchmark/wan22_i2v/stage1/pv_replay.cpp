// SPDX-License-Identifier: Apache-2.0
// Build against CuTe's exported host wrapper, outside the SGLang container.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "wan.h"

static void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static std::vector<char> read_bytes(const std::string& name) {
  std::ifstream file(name, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() <= 0) throw std::runtime_error(name);
  std::vector<char> bytes(file.tellg());
  file.seekg(0);
  if (!file.read(bytes.data(), bytes.size())) throw std::runtime_error(name);
  return bytes;
}

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  int devices = 0;
  check(cudaGetDeviceCount(&devices));
  if (devices != 1) throw std::runtime_error("Expose GPU 0 alone");
  check(cudaSetDevice(0));
  const float tau = std::stof(argv[1]);
  const auto expected = read_bytes(std::string("ref") + argv[1] + ".bin");
  std::map<std::string, void*> buffers;
  auto buffer = [&](const std::string& name) -> void* {
    auto& ptr = buffers[name];
    if (ptr) return ptr;
    if (name == "out") {
      check(cudaMalloc(&ptr, expected.size()));
      check(cudaMemset(ptr, 0, expected.size()));
    } else {
      auto bytes = read_bytes("../" + name + ".bin");
      check(cudaMalloc(&ptr, bytes.size()));
      check(cudaMemcpy(ptr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    return ptr;
  };
  wan_Kernel_Module_t mod{};
  wan_Kernel_Module_Load(&mod);
#include "invoke.inc"
  for (int i = 0; i < 5; ++i) {
    if (invoke() != 0) throw std::runtime_error("CuTe kernel launch failed");
  }
  check(cudaDeviceSynchronize());
  std::vector<char> result(expected.size());
  check(cudaMemcpy(result.data(), buffer("out"), result.size(), cudaMemcpyDeviceToHost));
  if (result != expected) throw std::runtime_error("AOT/JIT BF16 outputs differ");
  std::printf("tau=%g verified %zu bytes\n", tau, expected.size());
  wan_Kernel_Module_Unload(&mod);
  for (auto& pair : buffers) check(cudaFree(pair.second));
  return 0;
}
