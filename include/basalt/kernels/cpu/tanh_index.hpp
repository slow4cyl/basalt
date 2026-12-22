#pragma once
#include <cstdint>

// A read-only index of the installed device's positive high-argument tanhf.
// For each consecutive input i store a one at i + bits(tanh(x)) - bits(0.5).
// Monotonicity makes the offsets strictly increasing. A directory entry every
// 256 values bounds the number of words visited to recover an individual value.
namespace basalt::kernels::cpu {
struct alignas(64) TanhIndex {
    static constexpr unsigned start = 0x3f19999au;
    static constexpr unsigned stop = 0x41102cb4u;
    static constexpr unsigned base = 0x3f000000u;
    static constexpr unsigned limit = 0x3f800000u;
    static constexpr unsigned count = stop - start;
    static constexpr unsigned stride = 256;
    static constexpr unsigned slots = (count + stride - 1) / stride;
    static constexpr unsigned length = (count + limit - base + 63) / 64;
    unsigned long long words[length];
    unsigned first[slots];
    unsigned failed;
};
}
