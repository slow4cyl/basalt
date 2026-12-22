// MXFP4 x Q8_0. The input belongs to one ReLU-squared row. No predicted masks.
#pragma once
#include "basalt/kernels/cpu/native_expert.hpp"
#include "planes.hpp"
#include <algorithm>
#include <bit>
#include <new>
namespace basalt::kernels::cpu::sectors {
#if defined(__AVX512VBMI__)
namespace matched {
struct Step {
    struct Word {uint32_t offsets,input;} data[4];
    uint32_t used, scale,adjust;
};
struct alignas(64) Plan {
    Step step[32][8];
    int n[32];
};
}
#endif
struct Entry { uint32_t index, input, adjust; };
struct alignas(64) Plan {
    union {
        Entry terms[2][8][64];
#if defined(__AVX512VBMI__)
        matched::Plan device;
        static_assert(sizeof(device) <= sizeof(terms));
#endif
    };
    int used[2][8];
    bool valid;
};

// Each parity has eight independent dot lanes. Preserve the increasing order
// of nonzero terms in every lane. Reuse the same address after a skipped term.
// A half scale is either zero or a normal float in [2^-24,4]. The checked
// resident E8M0 range [48,170] keeps all nonzero products and sums normal.
// Zero scales can occur even with nonzero bytes after underflow.
inline void prepare(const uint8_t* input, Plan& p) {
    ::new (static_cast<void*>(&p.terms)) Entry[2][8][64];
    uint32_t signs = 0;
    p.valid = false;
    for (int a = 0; a < 2; ++a) {
        int used[8] = {};
        for (unsigned k = 0; k < 64; ++k) {
            const uint8_t* b = input + 34 * (2 * k + a);
            uint16_t d;
            std::memcpy(&d, b, sizeof d);
            if (d == 0) continue;
            if (d > 0x4400u) return;
            uint32_t adjust = std::bit_cast<uint32_t>(_cvtsh_ss(d)) - (128u << 23);
#pragma GCC unroll 8
            for (int g = 0; g < 8; ++g) {
                const uint32_t u = load32(b + 2 + 4 * g);
                signs |= u;
                // Missing halves may reread the other half, since their input is zero.
                const unsigned off0 = k * 1024u + (unsigned((u & 65535u) == 0) << 9);
                const unsigned off1 = k * 1024u + (unsigned((u >> 16) != 0) << 9);
                p.terms[a][g][used[g]] = {off0 | (off1 << 16), u, adjust};
                used[g] += u != 0;
            }
        }
        std::memcpy(p.used[a], used, sizeof used);
    }
    p.valid = !(signs & 0x80808080u);
}

struct Pair { __m512 a, b; };
inline Pair plus(Pair x, Pair y) { return {_mm512_add_ps(x.a, y.a), _mm512_add_ps(x.b, y.b)}; }
inline Pair product(const uint8_t* lane, const Entry* list, int n, int g, int half, __m512i order) {
    const auto lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto nibble = _mm512_set1_epi8(15);
    const auto zero = _mm512_setzero_si512();
    __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
    for (int i = 0; i < n; ++i) {
        const unsigned pos = list[i].index;
        const uint8_t* weights = lane + 4096 + 64 * g;
        auto low = _mm512_load_si512(weights + (pos & 65535u));
        auto high = _mm512_load_si512(weights + (pos >> 16));
        const auto w = _mm512_permutex2var_epi16(low, order, high);
        const auto u = _mm512_set1_epi32((int) list[i].input);
        const auto adj = _mm512_set1_epi32((int) list[i].adjust);
        const auto* s = reinterpret_cast<const __m128i*>(lane + ((pos >> 4) & 4032) + 32 * half);
        const auto e0 = _mm512_cvtepu8_epi32(_mm_load_si128(s));
        const auto e1 = _mm512_cvtepu8_epi32(_mm_load_si128(s + 1));
        const auto d0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e0, 23), adj));
        const auto d1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e1, 23), adj));
        const auto l = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, nibble));
        const auto h = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(w, 4), nibble));
        const auto dot0 = _mm512_dpbusd_epi32(zero, u, l);
        const auto dot1 = _mm512_dpbusd_epi32(zero, u, h);
        a = _mm512_fmadd_ps(d0, _mm512_cvtepi32_ps(dot0), a);
        b = _mm512_fmadd_ps(d1, _mm512_cvtepi32_ps(dot1), b);
    }
    return {a,b};
}

// Keep exceptional input semantics by handing reconstructed canonical rows to
// the ordinary kernel, using one tile of thread-local scratch on the stack.
[[gnu::noinline]] inline void fallback(const NativeFmt& f, const uint8_t* plane, const void* hq, float* dst, int lo, int hi) {
    NativeFmt u = f;
    u.down_sectors = false;
    u.n_embd = 32;
    u.down_off = 0;
    alignas(64) uint8_t tmp[32 * kStride];
    for (int r = lo; r < hi; r += 32) {
        int rows = std::min(hi - r, 32);
        for (int i = 0; i < rows; ++i) restore_row(plane, r + i, tmp + i * kStride);
        float* out = dst + r;
        native_down_rows(u, tmp, &hq, 1, &out, 0, rows);
    }
}

[[gnu::noinline]] inline void apply(const uint8_t* plane, const Plan& p, float* dst, int lo, int hi) {
    for (int r = lo & ~31; r < hi; r += 32) {
        const int half = (r >> 5) & 1;
        const uint8_t* tile = plane + (r >> 6) * kTile;
        // Pair 16-bit halves for each output into a 4-byte VNNI lane.
        const auto order = _mm512_add_epi16(_mm512_set1_epi16(short(half * 16)),
            _mm512_setr_epi32(0x200000, 0x220002, 0x240004, 0x260006, 0x280008, 0x2a000a, 0x2c000c, 0x2e000e,
                              0x210001, 0x230003, 0x250005, 0x270007, 0x290009, 0x2b000b, 0x2d000d, 0x2f000f));
        Pair sums[8];
        for (int g = 0; g < 8; ++g) {
            Pair a = product(tile, p.terms[0][g], p.used[0][g], g, half, order);
            Pair b = product(tile + kParity, p.terms[1][g], p.used[1][g], g, half, order);
            sums[g] = plus(a, b);
        }
        for (int d = 4; d; d >>= 1)
            for (int i = 0; i < d; ++i) sums[i] = plus(sums[i], sums[i + d]);
        if (r >= lo && r + 32 <= hi) {
            _mm512_storeu_ps(dst + r, sums[0].a);
            _mm512_storeu_ps(dst + r + 16, sums[0].b);
        } else {
            alignas(64) float block[32];
            _mm512_store_ps(block, sums[0].a);
            _mm512_store_ps(block + 16, sums[0].b);
            const int start = std::max(lo, r), end = std::min(hi, r + 32);
            std::memcpy(dst + start, block + (start - r), (end - start) * sizeof(float));
        }
    }
}
} // namespace basalt::kernels::cpu::sectors
