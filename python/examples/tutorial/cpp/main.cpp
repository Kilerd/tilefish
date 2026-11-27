#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include "tilefish.hpp"

// device memory holding the bytes of a file (error checks of the CUDA runtime left out)
static tilefish::Region upload(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(f), {}};
    void* p = nullptr;
    cudaMalloc(&p, bytes.size());
    cudaMemcpy(p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice);
    return {reinterpret_cast<uint64_t>(p), bytes.size(), 0};
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: host_cpp <plan digest>\n";
        return 2;
    }
    using tilefish::Bf16;
    auto ctx = tilefish::Context::primary(0);  // the CUDA runtime's context of device 0
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    auto run = tilefish::LaunchPlan::load("build/", argv[1]).instantiate(ctx, stream);
    auto model = run.bind_weights({
        {"w_norm", tilefish::TensorRef<Bf16>(upload("data/w_norm.bin"), {512})},
        {"w", tilefish::TensorRef<Bf16>(upload("data/w.bin"), {512, 512})},
        {"b", tilefish::TensorRef<Bf16>(upload("data/b.bin"), {512})},
    });

    tilefish::Region x = upload("data/x.bin"), y{0, 64 * 512 * 2, 0};
    cudaMalloc(reinterpret_cast<void**>(&y.address), y.bytes);
    model.launch(stream, {{"x", tilefish::TensorRef<Bf16>(x, {64, 512})}, {"out0", tilefish::TensorMut<Bf16>(y, {64, 512})}});
    cudaStreamSynchronize(stream);

    std::vector<char> out(y.bytes);
    cudaMemcpy(out.data(), reinterpret_cast<void*>(y.address), y.bytes, cudaMemcpyDeviceToHost);
    std::ofstream("data/y_cpp.bin", std::ios::binary).write(out.data(), out.size());
    std::cout << "wrote data/y_cpp.bin\n";
}
