// src/models/mistral5/kernels/gdp_window.cuh - independent projection and convolution blocks for a single window.
// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Adjacent AB and convolution blocks have disjoint destinations. The matrix input
// is the same 3072-element float activation that produced the MXFP8 projection.
// Reproduce native_bf16's FTZ multiply/add and the exact eight-warp reduction.
namespace joined_ab {
__device__ __forceinline__ float fma_ftz(float a, float x, float s) {
    asm("fma.rn.ftz.f32 %0,%1,%2,%3;" : "=f"(s) : "f"(a), "f"(x), "f"(s));
    return s;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    asm("add.rn.ftz.f32 %0,%1,%2;" : "=f"(a) : "f"(a), "f"(b));
    return a;
}
template <int T> __device__ __forceinline__ float scatter(float (&a)[T]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= T; off >>= 1)
#pragma unroll
        for (int i = 0; i < T; ++i)
            a[i] = add_ftz(a[i], __shfl_xor_sync(0xffffffffu, a[i], off, 32));
#pragma unroll
    for (int half = T / 2; half; half >>= 1) {
        const bool up = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float mine = up ? a[i + half] : a[i];
            const float other = up ? a[i] : a[i + half];
            a[i] = add_ftz(mine, __shfl_xor_sync(0xffffffffu, other, half, 32));
        }
    }
    return a[0];
}
template <int T>
__device__ __forceinline__ void prepare_stage(int b, const float* __restrict__ proj, const float* __restrict__ history,
                                              const float* __restrict__ weights, const float* __restrict__ x,
                                              const uint16_t* __restrict__ w_ab, const float* __restrict__ a_log,
                                              const float* __restrict__ dt, int rows, float* __restrict__ conv,
                                              float* __restrict__ rec, float* __restrict__ ab) {
    constexpr int C = 16896, E = 3072, W = 18432, A = 96, H = 24;
    const int t = threadIdx.x;
    if (b < A) {
        uint32_t wd[6];
#pragma unroll
        for (int i = 0; i < 6; ++i)
            wd[i] = reinterpret_cast<const uint32_t*>(w_ab + b * E)[t + 256 * i];
        bk::pdl_wait();
        float a[T] = {};
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float lo = __uint_as_float(wd[i] << 16), hi = __uint_as_float(wd[i] & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float2 h = (j < rows) ? reinterpret_cast<const float2*>(x + j * E)[t + 256 * i] : make_float2(0, 0);
                a[j] = fma_ftz(lo, h.x, a[j]);
                a[j] = fma_ftz(hi, h.y, a[j]);
            }
        }
        __shared__ float p[T][9];
        const float s = scatter(a);
        if ((t & 31) < T) p[t & 31][t >> 5] = s;
        __syncthreads();
        if (t < rows) {
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                q[i] = add_ftz(add_ftz(p[t][i], 0.f), 0.f);
            const float left = add_ftz(add_ftz(q[0], q[4]), add_ftz(q[2], q[6]));
            const float right = add_ftz(add_ftz(q[1], q[5]), add_ftz(q[3], q[7]));
            const float z = add_ftz(left, right);
            ab[t * A + b] = b < H ? expf(-expf(a_log[b]) * softplusf(z + dt[b])) : 1.f / (1.f + expf(-z));
        }
        return;
    }
    // Each 256-lane block processes two complete 128-element vectors from the same row.
    constexpr int per = C / 256;
    const int r = (b - A) / per, c = ((b - A) % per) * 256 + t;
    const float4 a = reinterpret_cast<const float4*>(weights)[c];
    bk::pdl_wait();
    float acc = 0.f;
    const float w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = r + j - 3;
        const float z = row < 0 ? history[(row + 3) * C + c] : proj[row * W + c];
        acc += w[j] * z;
        if (j == 3) rec[r * C + c] = z;
    }
    float y = acc / (1.f + expf(-acc));
    if (c < 128 * 96) {
        __shared__ float values[256];
        const int v = t & 127;
        float* s = values + (t & 128);
        s[v] = y;
        __syncthreads();
        if (v < 32) {
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sq += s[v + 32 * j] * s[v + 32 * j];
            sq = warp_sum(sq);
            if (!v) s[0] = 1.f / sqrtf(sq + 1e-6f);
        }
        __syncthreads();
        y *= s[0];
    }
    conv[r * C + c] = y;
}
template <int T>
__global__ __launch_bounds__(256) void prepare_kernel(const float* __restrict__ proj, const float* __restrict__ history,
                                                      const float* __restrict__ weights, const float* __restrict__ x,
                                                      const uint16_t* __restrict__ w_ab, const float* __restrict__ a_log,
                                                      const float* __restrict__ dt, int rows, float* __restrict__ conv,
                                                      float* __restrict__ rec, float* __restrict__ ab) {
    prepare_stage<T>(blockIdx.x, proj, history, weights, x, w_ab, a_log, dt, rows, conv, rec, ab);
}
} // namespace joined_ab
