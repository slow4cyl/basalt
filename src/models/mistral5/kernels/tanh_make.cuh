#pragma once
#include "basalt/kernels/cpu/tanh_index.hpp"
#include <cuda_runtime.h>
namespace basalt::models::mistral5 {
namespace {
using HostIndex = kernels::cpu::TanhIndex;
// Use the same CUDA translation unit precision as the target up projection.
__global__ void build_tanh_index(HostIndex* t, float cap) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned x = HostIndex::start + i;
    const unsigned y = __float_as_uint(tanhf((__uint_as_float(x) * 16.f) / cap));
    unsigned prev = __shfl_up_sync(0xffffffffu, y, 1);
    if (i >= HostIndex::count) {
        if (y != HostIndex::limit) atomicOr(&t->failed, 1u);
        return;
    }
    if ((i & 31) == 0 && i != 0)
        prev = __float_as_uint(tanhf((__uint_as_float(x - 1) * 16.f) / cap));
    if (y < HostIndex::base || y > HostIndex::limit || (i && (y < prev || y - prev > 2))) {
        atomicOr(&t->failed, 2u);
        return;
    }
    const unsigned pos = i + y - HostIndex::base;
    if (i % HostIndex::stride == 0) t->first[i / HostIndex::stride] = pos;
    atomicOr(&t->words[pos / 64], 1ull << (pos & 63));
}
}
cudaError_t make_tanh_index(kernels::cpu::TanhIndex* table, float cap) {
    if (table == nullptr || cap != 16.f) return cudaErrorInvalidValue;
    HostIndex* d = nullptr;
    cudaError_t status = cudaMalloc(&d, sizeof(*d));
    if (status != cudaSuccess) return status;
    status = cudaMemset(d, 0, sizeof(*d));
    if (status == cudaSuccess) {
        build_tanh_index<<<HostIndex::count / 256 + 1, 256>>>(d, cap);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaMemcpy(table, d, sizeof(*table), cudaMemcpyDeviceToHost);
    const auto released = cudaFree(d);
    return status == cudaSuccess ? released : status;
}
}
