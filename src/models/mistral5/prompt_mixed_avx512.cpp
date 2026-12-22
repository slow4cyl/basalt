// Integer alignment for a 32-column mixed dot. Keep the accumulator between blocks in FP32 encoding.
#include "models/mistral5/prompt_mixed.hpp"
#include "../../kernels/cpu/sectors/planes.hpp"
#include <immintrin.h>
#include <cstdint>
#include <bit>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cassert>
#include <array>

namespace basalt::models::mistral5 {
namespace {
using I = __m512i;
using Bits = uint32_t;
struct alignas(64) Tile {
    I upper, lower, exp;
    int scale, maxpow;
    bool any;
};
static inline bool prepare(Tile& t, const uint8_t* code, int scale) {
    int16_t hi[32], lo[32], exp[32];
    int maxpow = -128;
    // In units of 2^-9 each finite E4M3 value is an integer. Two signed words hold
    // the high part and three low bits so both dot products can use word multiplies.
    for (int i = 0; i < 32; ++i) {
        const auto c = code[(i >> 1) + 16 * (i & 1)];
        if ((c & 127) == 127)
            return false;
        int e = (c & 127) >> 3;
        int v = ((c & 7) + (e ? 8 : 0)) << std::max(e - 1, 0);
        if (c & 128)
            v = -v;
        hi[i] = int16_t(v >> 3);
        lo[i] = int16_t(v & 7);
        exp[i] = v ? std::max(3, int((c & 0x7f) >> 3) + 2) : -128;
        maxpow = std::max(maxpow, int(exp[i]));
    }
    t.upper = _mm512_loadu_si512(hi);
    t.lower = _mm512_loadu_si512(lo);
    t.exp = _mm512_loadu_si512(exp);
    t.scale = scale - 264;
    t.maxpow = maxpow;
    t.any = maxpow >= 0;
    // Zero blocks have no contribution and can have an all-zero scale byte.
    return !t.any || (scale > 0 && scale < 255);
}
inline I unpack(const uint8_t* p) {
    __m256i w = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    return _mm512_cvtepu8_epi16(_mm256_or_si256(w, _mm256_slli_epi16(w, 4)));
}
// Weight codes in units of 2^-1. The index tables repeat across the unused high index bit.
alignas(64) inline constexpr int16_t weights[32] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                                    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
alignas(64) inline constexpr int16_t powers[32] = {-128, 1, 1, 1, 2, 2, 3, 3, -128, 1, 1, 1, 2, 2, 3, 3,
                                                   -128, 1, 1, 1, 2, 2, 3, 3, -128, 1, 1, 1, 2, 2, 3, 3};
inline int dot(const Tile& t, I ws) {
    I vals = _mm512_slli_epi32(_mm512_madd_epi16(t.upper, ws), 3);
    return _mm512_reduce_add_epi32(_mm512_dpwssd_epi32(vals, t.lower, ws));
}
inline int truncated(const Tile& t, I ws, int d) {
    if (d >= 22)
        return 0;
    auto product = [&](__m256i wi, __m256i high, __m256i low) {
        const I a = _mm512_or_si512(_mm512_slli_epi32(_mm512_cvtepi16_epi32(high), 3), _mm512_cvtepu16_epi32(low));
        const I p = _mm512_mullo_epi32(a, _mm512_cvtepi16_epi32(wi));
        const I bias = _mm512_srli_epi32(p, 31);
        const I v = _mm512_mask_add_epi32(p, _mm512_test_epi32_mask(bias, bias), p, _mm512_set1_epi32((1 << d) - 1));
        return _mm512_sra_epi32(v, _mm_cvtsi32_si128(d));
    };
    I x = product(_mm512_castsi512_si256(ws), _mm512_castsi512_si256(t.upper), _mm512_castsi512_si256(t.lower));
    I y = product(_mm512_extracti64x4_epi64(ws, 1), _mm512_extracti64x4_epi64(t.upper, 1),
                  _mm512_extracti64x4_epi64(t.lower, 1));
    return _mm512_reduce_add_epi32(_mm512_add_epi32(x, y));
}
inline int largest(const Tile& t, I idx) {
    I e = _mm512_add_epi16(t.exp, _mm512_permutexvar_epi16(idx, _mm512_load_si512(powers)));
    I l = _mm512_srai_epi32(_mm512_slli_epi32(e, 16), 16), h = _mm512_srai_epi32(e, 16);
    return _mm512_reduce_max_epi32(_mm512_max_epi32(l, h));
}
// Precondition: all scales and intermediate results are finite, in normal range or exact zero.
// Refuse outside this envelope and let the original path handle that complete pair.
inline Bits pack(int64_t v, int e, bool& valid) {
    if (!v)
        return 0;
    uint64_t u = uint64_t(v < 0 ? -v : v);
    int bit = int(std::bit_width(u)) - 1;
    int pos = bit + e + 127;
    if ((unsigned) (pos - 1) >= 254u) [[unlikely]] {
        valid = false;
        return 0;
    }
    uint32_t raw = uint32_t((u << (63 - bit)) >> 40);
    return (uint32_t(pos - 1) << 23) + raw + (v < 0 ? 0x80000000u : 0u);
}
inline Bits fma32(Bits c, const Tile& x, uint8_t e, I idx, bool& valid) {
    const int scale = x.scale + e;
    // Check the actual product quantum. In integer units every nonzero contribution is
    // at least 2^-126. Even 4096 same-sign terms stay below 2^(22 + 12 + 90).
    if (static_cast<unsigned>(scale + 126) > 216u || e == 0 || e == 255) [[unlikely]] {
        valid = false;
        return c;
    }
    I vals = _mm512_permutexvar_epi16(idx, _mm512_load_si512(weights));
    if ((c & 0x7fffffffu) == 0)
        return pack(dot(x, vals), scale, valid);
    int ec = int((c >> 23) & 255u) - 127 - scale;
    // Align at the largest sum of input exponents or the running accumulator.
    // Keep 25 fractional bits, truncating each aligned contribution toward zero.
    // The largest input product exponent is 20 in these integer units. Only
    // a larger accumulator can require truncating individual products.
    int delta = ec - 25;
    int cm = int((c & 0x7fffffu) + 0x800000u) << 2;
    int64_t p;
    if (delta > 0) [[unlikely]] {
        p = truncated(x, vals, delta);
    } else {
        const int g = dot(x, vals);
        // If the accumulator has at least two spare bits the exact product
        // exponent cannot influence the sum. Otherwise account for cancellation.
        if (ec < x.maxpow + 1) [[unlikely]] {
            const int top = largest(x, idx);
            if (top < 0)
                return c;
            const int gap = std::max(top - ec, 0);
            cm >>= std::min(gap, 26);
            delta += gap;
        }
        if (g == 0)
            p = 0;
        else {
            assert(delta <= 0 && delta >= -21);
            p = int64_t(g) * (int64_t(1) << -delta);
        }
    }
    p += (c >> 31) ? -cm : cm;
    return pack(p, scale + delta, valid);
}
// One aligned word contains the codes for rows r, r+8, r+16, r+24.
// Only a single gather is needed for the four dot products. Permute into
// two 32-byte halves, each in the same i, i+16 order as the input tiles.
inline I gather_four(const uint8_t* src) {
    alignas(64) static constexpr auto table = [] {
        std::array<uint8_t, 64> a{};
        for (int i = 0; i < 64; ++i) {
            int j = (i % 32) / 2;
            int word = j / 4 + (i & 1) * 4 + (j & 2) * 4;
            a[i] = uint8_t(4 * word + (j & 1) + 2 * (i / 32));
        }
        return a;
    }();
    const I pos = _mm512_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960);
    const I words = _mm512_i32gather_epi32(pos, src, 1);
    return _mm512_permutexvar_epi8(_mm512_load_si512(table.data()), words);
}

// Walk a whole 64-output stripe before advancing to the next input
// block. Keep each output's accumulation order and invalid-scale checks.
inline bool sector_product(const uint8_t* w, const Tile* t, float* dst, int rows) {
    using namespace kernels::cpu::sectors;
    bool valid = true;
    for (int block = 0; block < rows; block += 64) {
        alignas(64) Bits c[64] = {};
        for (int b = 0; b < 128; ++b) {
            const Tile& x = t[b];
            if (!x.any) continue;
            const uint8_t* lane = stripe(w, block, b);
            const uint8_t* scale = lane + (b >> 1) * 64;
            for (int half : {0, 32}) {
                for (int r = half; r < half + 8; ++r) {
                    const I q = gather_four(word(lane, r, b));
                    const I lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(q));
                    const I hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(q, 1));
                    c[r]      = fma32(c[r],      x, scale[r],      lo, valid);
                    c[r + 8]  = fma32(c[r + 8],  x, scale[r + 8],  hi, valid);
                    c[r + 16] = fma32(c[r + 16], x, scale[r + 16], _mm512_srli_epi16(lo, 4), valid);
                    c[r + 24] = fma32(c[r + 24], x, scale[r + 24], _mm512_srli_epi16(hi, 4), valid);
                }
            }
        }
        std::memcpy(dst + block, c, sizeof(c));
    }
    return valid;
}

template <int K, bool Sectors = false> bool multiply(const uint8_t* w, const uint8_t* code, const uint8_t* scales, float* dst, int rows) {
    constexpr int blocks = K / 32;
    alignas(64) Tile t[blocks];
    for (int b = 0; b < blocks; ++b)
        if (!prepare(t[b], code + 32 * b, scales[b]))
            return false;
    if constexpr (Sectors) {
        static_assert(K == 4096);
        assert(rows == 768);
        return sector_product(w, t, dst, rows);
    }
    bool valid = true;
    for (int n = 0; n < rows; ++n) {
        Bits c = 0;
        for (int b = 0; b < blocks; ++b) {
            if (t[b].any) c = fma32(c, t[b], w[0], unpack(w + 1), valid);
            w += 17;
        }
        dst[n] = std::bit_cast<float>(c);
    }
    return valid;
}
inline unsigned locate(const uint32_t* limits, uint32_t bits) {
    unsigned i = 0;
    for (unsigned bit = 64; bit; bit >>= 1)
        if (limits[i + bit] <= bits)
            i += bit;
    return i;
}
inline void threshold(const PromptCuts& cuts, const float* x, int n, uint8_t* codes, uint8_t* scales) {
    for (int j = 0; j < n; j += 32) {
        uint32_t block[32], largest = 0;
        for (int i = 0; i < 32; ++i) {
            uint32_t t = std::bit_cast<uint32_t>(x[j + i]);
            block[i] = (t & 0x80000000u) ? 0 : t;
            largest = std::max(largest, block[i]);
        }
        unsigned s = locate(cuts.scale, largest);
        scales[j >> 5] = uint8_t(s);
        for (int i = 0; i < 32; ++i)
            codes[j + i] = uint8_t(locate(cuts.value[s], block[i]));
    }
}

} // namespace

bool prompt_pair(const PromptCuts& cuts, const uint8_t* weights, const uint8_t* act, const uint8_t* scales,
                 float* out, bool down_sectors) {
    constexpr int latent = 768, hidden = 4096, plane = latent * hidden / 32 * 17;
    alignas(64) float up[hidden];
    alignas(64) uint8_t codes[hidden], next[hidden / 32];
    if (!multiply<latent>(weights, act, scales, up, hidden))
        return false;
    threshold(cuts, up, hidden, codes, next);
    if (down_sectors) return multiply<hidden, true>(weights + plane, codes, next, out, latent);
    return multiply<hidden>(weights + plane, codes, next, out, latent);
}

} // namespace basalt::models::mistral5
