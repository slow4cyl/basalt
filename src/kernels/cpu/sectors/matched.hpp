// Single-GPU decode only. Use the existing worker scratch. The host and the
// device share 24 input scales and codes, projection grouping and reduction order.
// The high branch reads the shape-checked index built when this option is enabled.
#pragma once
#include <cmath>
#include <bit>
#include "basalt/kernels/cpu/tanh_index.hpp"
namespace basalt::kernels::cpu::sectors::matched {
[[gnu::noinline]] inline bool prepare(const uint8_t* x, Plan& plan) {
    uint32_t signs = 0;
    for (unsigned j = 0; j < 32; ++j) {
        int used = 0;
        for (unsigned b = j >> 1; b < 128; b += 16) {
            auto* z = x + 34 * b;
            uint16_t d;
            std::memcpy(&d, z, 2);
            if (d == 0)
                continue;
            if (d > 0x4400u)
                return false;
            unsigned count = 0;
            auto& s = plan.step[j][used];
            for (int t = 0; t < 4; t++) {
                unsigned g = 2 * (j & 1) + (t & 1) + 2 * (t & 2);
                uint32_t u;
                std::memcpy(&u, z + 2 + 4 * g, 4);
                const unsigned pos = 1024 * (b / 2) + 64 * g;
                const unsigned p = pos + 512 * ((u & 65535u) == 0), q = pos + 512 * ((u >> 16) != 0);
                s.data[count] = {p | (q << 16), u};
                signs |= u;
                count += u != 0;
            }
            s.used = count;
            s.scale = 64 * (b / 2);
            s.adjust = std::bit_cast<uint32_t>(_cvtsh_ss(d)) - (128u << 23);
            used += count > 0;
        }
        plan.n[j] = used;
    }
    return !(signs & 0x80808080u);
}
inline Pair project(const uint8_t* lane, const Plan& p, int j, int half, __m512i order) {
    const auto lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const auto nibble = _mm512_set1_epi8(15);
    const auto zero = _mm512_setzero_si512();
    __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
    const uint8_t* weights = lane + 4096;
    for (int i = 0; i < p.n[j]; i++) {
        const auto& item = p.step[j][i];
        const auto* s = reinterpret_cast<const __m128i*>(lane + item.scale + 32 * half);
        const auto d0 = _mm512_cvtepu8_epi32(_mm_load_si128(s));
        const auto d1 = _mm512_cvtepu8_epi32(_mm_load_si128(s + 1));
        const auto adj = _mm512_set1_epi32(item.adjust);
        const auto x0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(d0, 23), adj));
        const auto x1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(d1, 23), adj));
        auto sum0 = zero, sum1 = zero;
        for (unsigned q = 0; q < item.used; q++) {
            const auto parts = item.data[q];
            auto v = _mm512_load_si512(weights + (parts.offsets & 65535u));
            auto w = _mm512_load_si512(weights + (parts.offsets >> 16));
            const auto full = _mm512_permutex2var_epi16(v, order, w);
            const auto u = _mm512_set1_epi32(parts.input);
            auto low = _mm512_shuffle_epi8(lut, _mm512_and_si512(full, nibble));
            auto high = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(full, 4), nibble));
            sum0 = _mm512_dpbusd_epi32(sum0, u, low);
            sum1 = _mm512_dpbusd_epi32(sum1, u, high);
        }
        a = _mm512_fmadd_ps(x0, _mm512_cvtepi32_ps(sum0), a);
        b = _mm512_fmadd_ps(x1, _mm512_cvtepi32_ps(sum1), b);
    }
    return {a, b};
}
[[gnu::noinline]] inline void apply(const uint8_t* plane, const Plan& plan, float* out, int lo, int hi) {
    for (int r = lo & ~31; r < hi; r += 32) {
        const int half = (r >> 5) & 1;
        const uint8_t* tile = plane + (r >> 6) * sectors::kTile;
        const auto order = _mm512_add_epi16(
            _mm512_set1_epi16(short(half * 16)),
            _mm512_setr_epi32(0x200000, 0x220002, 0x240004, 0x260006, 0x280008, 0x2a000a, 0x2c000c, 0x2e000e, 0x210001,
                              0x230003, 0x250005, 0x270007, 0x290009, 0x2b000b, 0x2d000d, 0x2f000f));
        Pair sums[16];
        for (int j = 0; j < 16; j++) {
            auto* lane = tile + sectors::kParity * ((j >> 1) & 1);
            auto x = project(lane, plan, j, half, order);
            auto y = project(lane, plan, j + 16, half, order);
            sums[j] = sectors::plus(x, y);
        }
        for (int d = 8; d; d >>= 1)
            for (int i = 0; i < d; ++i)
                sums[i] = sectors::plus(sums[i], sums[i + d]);
        if (r >= lo && r + 32 <= hi) {
            _mm512_storeu_ps(out + r, sums[0].a);
            _mm512_storeu_ps(out + r + 16, sums[0].b);
        } else {
            alignas(64) float block[32];
            _mm512_store_ps(block, sums[0].a);
            _mm512_store_ps(block + 16, sums[0].b);
            const int start = std::max(lo, r), end = std::min(hi, r + 32);
            std::memcpy(out + start, block + (start - r), (end - start) * sizeof(float));
        }
    }
}
} // namespace basalt::kernels::cpu::sectors::matched

namespace basalt::kernels::cpu::sectors::sameorder {
using V = __m512i;
struct alignas(64) Inputs {
    V a[4];
    __m512 d;
};
struct Indices {
    alignas(64) uint8_t exp[64], lo[64], hi[64];
    consteval Indices() {
        for (int i = 0; i < 64; i++) {
            int b = i / 8, h = (i / 4) & 1;
            exp[i] = 17 * b;
            lo[i] = 17 * b + 1 + 8 * h + i % 4;
            hi[i] = lo[i] + 4;
        }
    }
};
constexpr Indices offsets{};
inline void prep(const uint8_t* src, Inputs* out) {
    for (int p = 0; p < 3; ++p) {
        alignas(64) uint32_t words[4][16];
        alignas(64) float scale[16];
        for (int j = 0; j < 16; ++j) {
            auto x = src + 34 * (8 * p + (j >> 1));
            uint16_t d;
            std::memcpy(&d, x, 2);
            scale[j] = _cvtsh_ss(d);
            for (int k = 0; k < 4; k++)
                std::memcpy(words[k] + j, x + 2 + 8 * (j & 1) + 16 * (k & 1) + 4 * (k >> 1), 4);
        }
        out[p].d = _mm512_load_ps(scale);
        for (int k = 0; k < 4; k++)
            out[p].a[k] = _mm512_load_si512(words[k]);
    }
}
struct Weights {
    V x, y;
    __m512 d;
};
inline V nibs(V a, V b, V key, const uint8_t* p, int k) {
    auto data = _mm512_permutex2var_epi8(a, key, b);
    uint32_t last;
    std::memcpy(&last, p + 128 + 4 * k, 4);
    return _mm512_mask_set1_epi32(data, 0x8000, last);
}
inline Weights load(const uint8_t* p) {
    const V a = _mm512_loadu_si512(p), b = _mm512_loadu_si512(p + 64);
    const V e =
        _mm512_and_si512(_mm512_permutex2var_epi8(a, _mm512_load_si512(offsets.exp), b), _mm512_set1_epi32(255));
    V s = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const auto tiny = _mm512_cmp_epi32_mask(e, _mm512_set1_epi32(2), _MM_CMPINT_LT);
    if (__builtin_expect(tiny != 0, 0))
        s = _mm512_mask_sllv_epi32(s, tiny, _mm512_set1_epi32(0x00200000), e);
    return {nibs(a, b, _mm512_load_si512(offsets.lo), p, 0), nibs(a, b, _mm512_load_si512(offsets.hi), p, 1),
            _mm512_castsi512_ps(s)};
}
inline V add_pair(V acc, V w, V lo, V hi) {
    const V lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const V v = _mm512_set1_epi8(15);
    V l = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, v));
    V h = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(w, 4), v));
    const auto x0 = _mm512_mask_sub_epi8(lo, _mm512_test_epi8_mask(w, _mm512_set1_epi8(8)), _mm512_setzero_si512(), lo);
    const auto x1 = _mm512_mask_sub_epi8(hi, _mm512_movepi8_mask(w), _mm512_setzero_si512(), hi);
    return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(acc, l, x0), h, x1);
}
inline __m512 value(Weights w, const Inputs& x) {
    auto a = add_pair(_mm512_setzero_si512(), w.x, x.a[0], x.a[1]);
    auto b = add_pair(a, w.y, x.a[2], x.a[3]);
    return _mm512_cvtepi32_ps(b);
}
inline float reduce(__m512 x) {
    auto v = _mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps(x, 1));
    auto w = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    w = _mm_add_ps(w, _mm_movehl_ps(w, w));
    w = _mm_add_ss(w, _mm_movehdup_ps(w));
    return _mm_cvtss_f32(w);
}
[[gnu::noinline]] inline void project(const uint8_t* blob, const Inputs* act, float* out, int lo, int hi) {
    for (int r = lo; r < hi; r++) {
        const auto* p = blob + 408 * r;
        const auto a = load(p), b = load(p + 136), c = load(p + 272);
        auto x0 = _mm512_mul_ps(_mm512_mul_ps(a.d, act[0].d), value(a, act[0]));
        auto x2 = _mm512_fmadd_ps(_mm512_mul_ps(c.d, act[2].d), value(c, act[2]), x0);
        auto x1 = _mm512_mul_ps(_mm512_mul_ps(b.d, act[1].d), value(b, act[1]));
        asm("" : "+v"(x1));
        out[r] = reduce(_mm512_add_ps(x2, x1));
    }
}
} // namespace basalt::kernels::cpu::sectors::sameorder

namespace basalt::kernels::cpu {
inline float high_tanh(const TanhIndex& table, float v) {
    const unsigned raw = std::bit_cast<unsigned>(v);
    if (raw >= TanhIndex::stop)
        return 1.f;
    const unsigned i = raw - TanhIndex::start;
    const unsigned anchor = table.first[i / TanhIndex::stride];
    unsigned left = i % TanhIndex::stride;
    unsigned w = anchor / 64;
    auto mask = table.words[w] & (~0ull << (anchor % 64));
    for (;;) {
        const unsigned n = std::popcount(mask);
        if (left < n)
            break;
        left -= n;
        mask = table.words[++w];
    }
    const unsigned bit = std::countr_zero(_pdep_u64(1ull << left, mask));
    return std::bit_cast<float>(TanhIndex::base + w * 64 + bit - i);
}
} // namespace basalt::kernels::cpu

namespace basalt::kernels::cpu::sectors::transfer {
inline __m512 activate(__m512 u, const TanhIndex& table) {
    const auto zero = _mm512_setzero_ps();
    auto x = _mm512_mul_ps(_mm512_max_ps(u, zero), _mm512_set1_ps(.0625f));
    // The same low-argument polynomial and FMA evaluation as this CUDA build.
    // The high branch reads precomputed GPU results for this device.
    auto large = _mm512_cmp_ps_mask(x, _mm512_set1_ps(0.6f), _CMP_GE_OQ);
    auto square = _mm512_maskz_mul_ps(__mmask16(~large), x, x);
    auto constant = [](unsigned w) { return _mm512_set1_ps(std::bit_cast<float>(w)); };
    auto p = _mm512_fmadd_ps(square, constant(0x3c80f082u), constant(0xbd563caeu));
    p = _mm512_fmadd_ps(square, p, constant(0x3e085941u));
    p = _mm512_fmadd_ps(square, p, constant(0xbeaaa9edu));
    auto t = _mm512_fmadd_ps(_mm512_mul_ps(square, p), x, x);
    if (__builtin_expect(large != 0, 0)) {
        const auto sat = _mm512_cmp_ps_mask(x, _mm512_set1_ps(std::bit_cast<float>(TanhIndex::stop)), _CMP_GE_OQ);
        t = _mm512_mask_mov_ps(t, sat, _mm512_set1_ps(1.f));
        auto mask = __mmask16(large & ~sat);
        for (; mask; mask &= mask - 1) {
            unsigned i = std::countr_zero((unsigned)mask);
            t[i] = high_tanh(table, x[i]);
        }
    }
    t = _mm512_mul_ps(t, _mm512_set1_ps(16.f));
    return _mm512_mul_ps(t, t);
}
inline void apply(float* r, int lo, int hi, const TanhIndex& table) {
    int j = lo;
    for (; j + 16 <= hi; j += 16)
        _mm512_storeu_ps(r + j, activate(_mm512_loadu_ps(r + j), table));
    if (j < hi) {
        auto k = __mmask16((1u << (hi - j)) - 1);
        _mm512_mask_storeu_ps(r + j, k, activate(_mm512_maskz_loadu_ps(k, r + j), table));
    }
}
inline __m128i code(__m512 x, __m512 d) {
    // A nonzero maximum can underflow after division. Keep 0/0 out of the integer conversion.
    const auto den_ok = _mm512_cmp_ps_mask(d, _mm512_setzero_ps(), _CMP_NEQ_OQ);
    const auto nz = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_NEQ_OQ);
    const auto sat = _mm512_set1_ps(127.f);
    const auto r = _mm512_min_ps(_mm512_mask_div_ps(_mm512_maskz_mov_ps(nz, sat), den_ok, x, d), sat);
    const auto f = _mm512_roundscale_ps(r, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const auto hi = _mm512_cmp_ps_mask(r, _mm512_add_ps(f, _mm512_set1_ps(0.5f)), _CMP_GE_OQ);
    const auto n = _mm512_cvttps_epi32(r);
    return _mm512_cvtepi32_epi8(_mm512_mask_sub_epi32(n, hi, n, _mm512_set1_epi32(-1)));
}
inline void quant(const float* x, uint8_t* q) {
    for (int i = 0; i < 128; i++, x += 32, q += 34) {
        auto l = _mm512_loadu_ps(x), h = _mm512_loadu_ps(x + 16);
        const float maximum = _mm512_reduce_max_ps(_mm512_max_ps(l, h));
        if (maximum == 0.f) {
            std::memset(q, 0, 34);
            continue;
        }
        const float d = maximum / 127.f;
        auto scale = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        std::memcpy(q, &scale, 2);
        const auto divisor = _mm512_set1_ps(d);
        _mm_storeu_si128((__m128i*)(q + 2), code(l, divisor));
        _mm_storeu_si128((__m128i*)(q + 18), code(h, divisor));
    }
}
} // namespace basalt::kernels::cpu::sectors::transfer
