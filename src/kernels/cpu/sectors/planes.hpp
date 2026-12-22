// Private layout for a resident 768 x 4096 MXFP4 down matrix. The pack on disk is always canonical.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
namespace basalt::kernels::cpu::sectors {
inline constexpr size_t kPlane = 1671168;
inline constexpr size_t kTile = 139264;
inline constexpr size_t kParity = kTile / 2;
inline constexpr int kStride = 2176;
inline constexpr int kTiles = 12;
static_assert(kStride * 768 == kPlane && kTile * kTiles == kPlane);

// A tile spans 64 outputs. Each block parity stores 4096 exponent
// bytes followed by 64 blocks of codes. A cache line holds one input
// pair for all 64 outputs. Rows separated by 16 share a byte. Adjacent
// halfwords are eight rows apart so tensor tiles can read aligned words.
inline const uint8_t* stripe(const uint8_t* w, int row, int b) {
    return w + (row >> 6) * kTile + (b & 1) * kParity;
}
inline uint8_t power(const uint8_t* lane, int row, int b) {
    return lane[(b >> 1) * 64 + (row & 63)];
}
inline const uint8_t* word(const uint8_t* lane, int row, int b) {
    return lane + 4096 + (b >> 1) * 1024 + (row & 32) + (row & 7) * 4 + ((row & 8) >> 2);
}
inline uint32_t load32(const uint8_t* p) {
    uint32_t w;
    std::memcpy(&w, p, sizeof(w));
    return w;
}
inline uint32_t quartet(const uint8_t* p) {
    uint16_t lo, hi;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 512, sizeof(hi));
    return lo | (uint32_t(hi) << 16);
}
// Restore the original 16 bytes. Byte i holds the nibbles for i and i + 16.
inline void codes(const uint8_t* p, int row, uint8_t* dst) {
    const unsigned shift = (row & 16) >> 2;
    for (int k = 0; k < 4; ++k) {
        const uint32_t a = quartet(p + k * 64) >> shift;
        const uint32_t b = quartet(p + (k + 4) * 64) >> shift;
        const uint32_t u = (a & 0x0f0f0f0fU) | ((b & 0x0f0f0f0fU) << 4);
        std::memcpy(dst + 4 * k, &u, sizeof(u));
    }
}
inline void restore_row(const uint8_t* plane, int row, uint8_t* dst) {
    for (int b = 0; b < 128; ++b) {
        const auto* lane = stripe(plane, row, b);
        dst[0] = power(lane, row, b);
        codes(word(lane, row, b), row, dst + 1);
        dst += 17;
    }
}
inline void revert(uint8_t* plane) {
    alignas(64) uint8_t tmp[kTile];
    for (int tile = 0; tile < kTiles; ++tile, plane += kTile) {
        for (int r = 0; r < 64; ++r) restore_row(plane, r, tmp + r * kStride);
        std::memcpy(plane, tmp, kTile);
    }
}

inline void store(uint8_t* p, __m256i x) {
    const auto low = _mm256_castsi256_si128(x);
    const auto high = _mm256_extracti128_si256(x, 1);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), low);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 512), _mm_srli_si128(low, 8));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 256), high);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 768), _mm_srli_si128(high, 8));
}
// Rearrange all nibbles even if an exponent falls outside the fast path. The
// caller can then undo the whole operation without a second copy of the model.
inline bool arrange(uint8_t* plane) {
    alignas(64) uint8_t tmp[kTile];
    int outside = 0;
    const __m128i lo = _mm_set1_epi8(15);
    for (int tile = 0; tile < kTiles; ++tile, plane += kTile) {
        for (int b = 0; b < 128; ++b) {
            uint8_t* lane = tmp + (b & 1) * kParity;
            uint8_t* scale = lane + (b >> 1) * 64;
            uint8_t* qs = lane + 4096 + (b >> 1) * 1024;
            for (int t = 0; t < 32; t += 4) {
                __m256i x[4];
                for (int i = 0; i < 4; ++i) {
                    const int r = (t & 16) * 2 + ((t + i) & 15) / 2 + 8 * (i & 1);
                    const uint8_t* p = plane + r * kStride + 17 * b;
                    const uint8_t* q = p + 16 * kStride;
                    scale[r] = *p;
                    scale[r + 16] = *q;
                    outside |= unsigned(*p - 48) > 122u;
                    outside |= unsigned(*q - 48) > 122u;
                    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
                    __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 1));
                    __m128i even = _mm_or_si128(_mm_and_si128(lo, a), _mm_andnot_si128(lo, _mm_slli_epi16(d, 4)));
                    __m128i odd = _mm_or_si128(_mm_and_si128(lo, _mm_srli_epi16(a, 4)), _mm_andnot_si128(lo, d));
                    x[i] = _mm256_set_m128i(odd, even);
                }
                __m256i t0 = _mm256_unpacklo_epi16(x[0], x[1]), t1 = _mm256_unpackhi_epi16(x[0], x[1]);
                __m256i t2 = _mm256_unpacklo_epi16(x[2], x[3]), t3 = _mm256_unpackhi_epi16(x[2], x[3]);
                store(qs + 2 * t,       _mm256_unpacklo_epi32(t0, t2));
                store(qs + 2 * t + 64,  _mm256_unpackhi_epi32(t0, t2));
                store(qs + 2 * t + 128, _mm256_unpacklo_epi32(t1, t3));
                store(qs + 2 * t + 192, _mm256_unpackhi_epi32(t1, t3));
            }
        }
        std::memcpy(plane, tmp, kTile);
    }
    return outside == 0;
}
} // namespace basalt::kernels::cpu::sectors
