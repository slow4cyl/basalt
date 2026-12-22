// src/prefill/mx8_prompt.cu - contiguous prompt products. Adapted from BasaltTP mx8_dense.cu (MIT, see LICENSE).
// Pipeline adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES).
#include "basalt/prefill/moe_mxfp8.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace basalt::prefill::mxfp8 {
namespace {
namespace ft = basalt::kernels::fp8_tma;

// One producer and twelve consumers share two alternating tiles. Each
// consumer accumulates 32 tokens by 64 features in the original K order.
constexpr int BT = 192, BR = 128, BK = 128, ST = 2, WT = 6, WR = 2;
constexpr int NT = (WT * WR + 1) * 32, WTOK = BT / WT, WROW = BR / WR, MT = WTOK / 16, MR = WROW / 8;
// A raw block begins at 4 * (K tile % 4) after its aligned address. Include
// those leading bytes and read the scale word and 128 codes at that offset.
constexpr int BLK = 132, BW = 144, ACT = ST * BT * BK, WGT = ST * BR * BW;
constexpr int SMEM = ACT + WGT + 2 * ST * sizeof(uint64_t);
static_assert(SMEM <= 99 * 1024 && ACT % 1024 == 0 && (BR * BW) % 128 == 0);
static_assert(BR * BW >= 16384 + 512);

struct Args {
    CUtensorMap tm[3];
    const uint8_t* a_scale;
    void* dst;
    uint8_t* relu2_scales;
    float relu2_cap;
    int ntok, tok_tiles, row_tiles, group, k_tiles, tiles;
};
static_assert(alignof(Args) >= 64);

// The activation and ordinary weight scales are packed by K. The 32-output
// layout packs four rows in each scale word, and the four lanes supply K.
template <bool PAIRS>
__device__ __forceinline__ void mma_mx(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa, unsigned sfb,
                                       unsigned short bid, unsigned short row) {
    constexpr unsigned short tid = 0;
    const unsigned short b_byte = PAIRS ? row : bid, b_lane = PAIRS ? bid : tid;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(bid), "h"(tid), "r"(sfb),
                   "h"(b_byte), "h"(b_lane));
}
// the TMA 128-byte swizzle of a [rows][128] tile
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

__device__ __forceinline__ void tma_load_3d(void* destination, const CUtensorMap* map, int c0, int c1, int c2,
                                            std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 :
                 : "r"(ft::smem_addr(destination)), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(ft::smem_addr(barrier))
                 : "memory");
}


template <bool RELU2, bool PAIRS>
__device__ __forceinline__ void dense_tiles(const Args& p, int cta, int ctas, unsigned char* raw) {
    static_assert(!(RELU2 && PAIRS));
    const int features = p.row_tiles * BR;
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT;
    auto* full = reinterpret_cast<std::uint64_t*>(raw + ACT + WGT);
    auto* empty = full + ST;
    // Traverse the token tiles in groups small enough to keep the activation codes in L2.
    const auto tile = [&](int b, int& row0, int& tok0) {
        const int first = b / (p.group * p.row_tiles) * p.group;
        const int gsz = min(p.group, p.tok_tiles - first), in = b - first * p.row_tiles;
        const int rt = in / gsz, tt = first + in % gsz;
        row0 = rt * BR;
        tok0 = tt * BT;
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            ft::cta_mbarrier_init(full + s, 1);
            ft::cta_mbarrier_init(empty + s, WT * WR);
        }
        ft::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (threadIdx.x >= NT - 32) {
        // the producer warp's first lane: the tensor copies; the ring's slot and phase run on across tiles
        if (threadIdx.x != NT - 32) return;
        int n = 0;
        for (int b = cta; b < p.tiles; b += ctas) {
            int row0, tok0;
            tile(b, row0, tok0);
            for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
                const int st = n % ST;
                ft::cta_mbarrier_wait(empty + st, 1u ^ ((n / ST) & 1u));
                if constexpr (PAIRS) {
                    ft::cta_mbarrier_arrive_expect_tx(full + st, BT * BK + 16384 + 512);
                    ft::tma_load_2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0,
                                    full + st);
                    tma_load_3d(wt + st * BR * BW, &p.tm[1], 0, kt * 32,
                                row0 >> 5, full + st);
                    ft::tma_load_2d(wt + st * BR * BW + 16384, &p.tm[2], kt * 128,
                                    row0 >> 5, full + st);
                } else {
                    ft::cta_mbarrier_arrive_expect_tx(full + st, BT * BK + BR * BW);   // a box past the tensor counts whole (zero filled)
                    ft::tma_load_2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0,
                                    full + st);
                    ft::tma_load_2d(wt + st * BR * BW, &p.tm[1],
                                    (kt * BLK) & ~15, row0, full + st);
                }
            }
        }
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int g = lane >> 2, q = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;   // the token whose scale this thread hands the mma (moe_mxfp8's)
    const int a_words = p.k_tiles;               // scale words a token
    int n = 0;
    for (int b = cta; b < p.tiles; b += ctas) {
        int row0, tok0;
        tile(b, row0, tok0);
        // this thread's tokens' scale words: tok_a + 16 mt (a token past the call: a zero word)
        const int tok_a = tok0 + wtk * WTOK + sfa_row;
        const unsigned* sa_ptr = reinterpret_cast<const unsigned*>(p.a_scale) + (int64_t) min(tok_a, p.ntok - 1) * a_words;
        const int sa_live = min(max((p.ntok - tok_a + 15) / 16, 0), MT);   // mt < sa_live: the token is in the call
        unsigned sfa_next[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sfa_next[mt] = mt < sa_live ? __ldg(sa_ptr + mt * 16 * a_words) : 0u;
        float acc[MT][MR][4] = {};
        for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
            const int st = n % ST;
            unsigned sfa[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                sfa[mt] = sfa_next[mt];
                if (kt + 1 < p.k_tiles) sfa_next[mt] = mt < sa_live ? __ldg(sa_ptr + mt * 16 * a_words + kt + 1) : 0u;
            }
            ft::cta_mbarrier_wait(full + st, (n / ST) & 1u);
            const unsigned char* as = act + st * BT * BK;
            unsigned sfb[MR];
            const unsigned char* ws = nullptr;
            if constexpr (PAIRS) {
                const auto* scales = reinterpret_cast<const uint32_t*>(wt + st * BR * BW + 16384);
#pragma unroll
                for (int ti = 0; ti < MR / 4; ++ti) {
                    const unsigned v = scales[(wrw * (MR / 4) + ti) * 32 + q * 8 + g];
#pragma unroll
                    for (int j = 0; j < 4; ++j) sfb[4 * ti + j] = v & ~__vcmpeq4(v, 0xffffffffu);
                }
            } else {
                // this warp's 64 weight rows of the stage, row g of each 8-row tile: the scale word at 4 kt mod 16
                ws = wt + st * BR * BW + (wrw * WROW + g) * BW + ((kt * BLK) & 15);
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const unsigned v = *reinterpret_cast<const uint32_t*>(ws + mr * 8 * BW);
                    sfb[mr] = v & ~__vcmpeq4(v, 0xffffffffu);   // a NaN scale byte (0xFF) as 0x00, as moe_mxfp8 takes it
                }
            }
            unsigned af[2][MT][4], bf[2][MR][2];
            auto load = [&](int ks, unsigned (&a)[MT][4], unsigned (&bb)[MR][2]) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ft::ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                    ft::smem_addr(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
                if constexpr (PAIRS) {
                    const unsigned char* ws_cd = wt + st * BR * BW;
#pragma unroll
                    for (int ti = 0; ti < MR / 4; ++ti) {
                        const auto* tile = ws_cd + (wrw * (MR / 4) + ti) * 4096 + ks * 1024 + 32 * q + 4 * g;
#pragma unroll
                        for (int f = 0; f < 2; ++f) {
                            const auto* w = reinterpret_cast<const uint32_t*>(tile + 512 * f);
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const int perm = j ? 0x7362 : 0x5140;
                                const unsigned ab = __byte_perm(w[0], w[32], perm);
                                const unsigned cd = __byte_perm(w[64], w[96], perm);
                                bb[4 * ti + 2 * j][f] = __byte_perm(ab, cd, 0x5410);
                                bb[4 * ti + 2 * j + 1][f] = __byte_perm(ab, cd, 0x7632);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        const unsigned char* r = ws + mr * 8 * BW + 4 + ks * 32 + 4 * q;
                        bb[mr][0] = *reinterpret_cast<const uint32_t*>(r);
                        bb[mr][1] = *reinterpret_cast<const uint32_t*>(r + 16);
                    }
                }
            };
            load(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr)
                        mma_mx<PAIRS>(acc[mt][mr], af[slot][mt], bf[slot][mr][0], bf[slot][mr][1],
                                      sfa[mt], sfb[mr], (unsigned short) ks, (unsigned short) (mr & 3));
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            ft::cta_fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) ft::cta_mbarrier_arrive(empty + st);
        }
        const int rw = row0 + wrw * WROW;
        if constexpr (RELU2) {
            static_assert(WROW == 64 && MR == 8, "relu2 epilogue expects 64 rows (2 MXFP8 blocks) per warp");
            const float cap = p.relu2_cap;
            const int64_t F = features;
            const int blk0 = rw >> 5;
            uint8_t* out_codes = static_cast<uint8_t*>(p.dst);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
                    const bool live = tk < p.ntok;
                    unsigned sbs[2];
#pragma unroll
                    for (int hb = 0; hb < 2; ++hb) {
                        float v[8];
                        float amax = 0.0f;
#pragma unroll
                        for (int r = 0; r < 4; ++r)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const float x = acc[mt][hb * 4 + r][2 * h + e];
                                const float c = fmaxf(cap * tanhf(x / cap), 0.0f);
                                v[2 * r + e] = c * c;
                                amax = fmaxf(amax, v[2 * r + e]);
                            }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        uint8_t sb = 0u;
                        float inv = 0.0f;
                        if (amax > 0.0f) {
                            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                            int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                            e = max(-127, min(127, e));
                            sb = (uint8_t) (e + 127);
                            inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                        }
                        sbs[hb] = sb;
                        unsigned pp[4];
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            pp[r] = (unsigned) (uint16_t) __nv_cvt_float2_to_fp8x2(
                                make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                        // Transpose 4 lanes x 4 uint16_t pairs -> 1 coalesced 8B (uint2) store per lane (32B sector).
                        const unsigned odd_q = (unsigned) (q & 1);
                        const unsigned y01 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[0] : pp[1], 1);
                        const unsigned r01 = odd_q ? (y01 | (pp[1] << 16)) : (pp[0] | (y01 << 16));
                        const unsigned y23 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[2] : pp[3], 1);
                        const unsigned r23 = odd_q ? (y23 | (pp[3] << 16)) : (pp[2] | (y23 << 16));
                        const bool hi_q = (q & 2) != 0;
                        const unsigned got = __shfl_xor_sync(0xffffffffu, hi_q ? r01 : r23, 2);
                        const uint2 packed = hi_q ? make_uint2(got, r23) : make_uint2(r01, got);
                        if (live) {
                            *reinterpret_cast<uint2*>(out_codes + (int64_t) tk * F + rw + hb * 32 + q * 8) = packed;
                        }
                    }
                    if (live && q == 0) {
                        *reinterpret_cast<uint16_t*>(p.relu2_scales + (int64_t) tk * (F >> 5) + blk0) =
                            (uint16_t) (sbs[0] | (sbs[1] << 8));
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
#pragma unroll
                for (int j = 0; j < MR; j += 2) {
                    const bool odd = (q & 1) != 0;
                    const float2 v0 = make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]);
                    const float2 v1 = make_float2(acc[mt][j + 1][2 * h], acc[mt][j + 1][2 * h + 1]);
                    const float2 send = odd ? v0 : v1;
                    const float2 got =
                        make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1));
                    const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                    const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                    if (tk >= p.ntok) continue;
                    *reinterpret_cast<float4*>(static_cast<float*>(p.dst) + (int64_t) tk * features + r) = o;
                }
            }
        }
    }
}

template <bool RELU2, bool PAIRS>
__global__ void __launch_bounds__(NT, 1) dense_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    dense_tiles<RELU2, PAIRS>(p, (int) blockIdx.x, (int) gridDim.x, raw);
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

// Encode the logical tensor. At a row boundary a partial box is zero-filled.
bool prepare(CUtensorMap& map, const void* base, cuuint64_t width, cuuint64_t height, cuuint64_t pitch,
             cuuint32_t x, cuuint32_t y, bool swizzle = false, cuuint64_t depth = 1,
             cuuint64_t stride = 0, cuuint32_t z = 1) {
    const EncodeFn encode = encode_fn();
    const cuuint64_t dim[] = {width, height, depth}, str[] = {pitch, stride};
    const cuuint32_t box[] = {x, y, z}, step[] = {1, 1, 1};
    return encode && encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, stride ? 3 : 2, const_cast<void*>(base),
                            dim, str, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <bool RELU2, bool PAIRS>
bool launch(const Product& p, cudaStream_t stream, int dev, int sms, int l2) {
    static std::atomic<bool> raised[64]{};
    if (!raised[dev].load(std::memory_order_acquire)) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, dense_kernel<RELU2, PAIRS>) != cudaSuccess ||
            cudaFuncSetAttribute(dense_kernel<RELU2, PAIRS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 SMEM) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (a.sharedSizeBytes % 1024) return false;
        raised[dev].store(true, std::memory_order_release);
    }

    Args d{};
    const int64_t k = p.w_cols, nr = p.w_rows, t = p.act_rows, pitch = k / BK * BLK;
    if (!prepare(d.tm[0], p.act, k, t, k, BK, BT, true)) return false;
    if constexpr (PAIRS) {
        // Four 32-output tiles. Each K step needs 4096 code bytes and
        // 128 scale bytes per tile. The whole box still transfers 16896 bytes.
        if (!prepare(d.tm[1], p.base, 128, k / BK * 32, 128, 128, 32, false, nr / 32, 32 * pitch, 4) ||
            !prepare(d.tm[2], p.base + 32 * k, k / BK * 128, nr / 32, 32 * pitch, 128, 4)) return false;
    } else if (!prepare(d.tm[1], p.base, pitch, nr, pitch, BW, BR)) return false;

    d.a_scale = static_cast<const uint8_t*>(p.act) + t * k;
    d.dst = RELU2 ? p.relu2_act : p.dst;
    if constexpr (RELU2) {
        d.relu2_scales = static_cast<uint8_t*>(p.relu2_act) + t * nr;
        d.relu2_cap = p.relu2_cap;
    }
    d.ntok = (int) t;
    d.tok_tiles = (int) ((t + BT - 1) / BT);
    d.k_tiles = (int) (k / BK);
    d.row_tiles = (int) (nr / BR);
    d.tiles = d.tok_tiles * d.row_tiles;
    d.group = std::clamp(l2 / 4 / (BT * (int) k), 1, d.tok_tiles);
    dense_kernel<RELU2, PAIRS><<<std::min(d.tiles, sms), NT, SMEM, stream>>>(d);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        basalt::log::error("basalt", "prefill MXFP8 dense product: %s", cudaGetErrorString(status));
        std::exit(1);
    }
    return true;
}

// Both kernels occupy one block per SM. Keep the simpler product unless the
// larger token tile removes at least one wave of useful work.
bool try_dense(const Product& p, cudaStream_t stream) {
    void* dst = p.relu2_act ? p.relu2_act : p.dst;
    if (p.n != 1 || !p.base || !p.act || !dst || p.w_off || p.blobs || p.ids || p.dst_ids ||
        p.dst_f16 || p.swiglu || p.w_mxfp4 || p.down_sectors ||
        p.act_rows <= kBlockTokens || p.act_rows > 16384 ||
        p.w_rows <= 0 || p.w_rows > 32768 || p.w_rows % BR ||
        p.w_cols <= 0 || p.w_cols > 32768 || p.w_cols % 512 ||
        ((uintptr_t(p.base) | uintptr_t(p.act) | uintptr_t(dst)) & 15)) return false;
    if (p.relu2_act) {
        if (p.pairs || p.relu2_rows != p.act_rows || !(p.relu2_cap > 0.f)) return false;
    } else if (p.ld_dst != p.w_rows) return false;

    int dev;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> count[64]{}, size[64]{};
    int sms = count[dev].load(std::memory_order_acquire);
    int l2 = size[dev].load(std::memory_order_relaxed);
    if (!sms) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0 ||
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) return false;
        size[dev].store(l2, std::memory_order_relaxed);
        count[dev].store(sms, std::memory_order_release);
    }
    const auto waves = [&](int tokens) {
        const int64_t tiles = (p.w_rows / BR) * ((p.act_rows + tokens - 1) / tokens);
        return (tiles + sms - 1) / sms;
    };
    if (waves(BT) >= waves(kBlockTokens)) return false;
    if (p.pairs) return launch<false, true>(p, stream, dev, sms, l2);
    if (p.relu2_act) return launch<true, false>(p, stream, dev, sms, l2);
    return launch<false, false>(p, stream, dev, sms, l2);
}
}  // namespace

void run_dense(const Product& p, void* stream) {
    if (!try_dense(p, (cudaStream_t) stream)) run(p, stream);
}
}  // namespace basalt::prefill::mxfp8
