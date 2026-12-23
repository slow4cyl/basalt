// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - Large shapes (from 1024 tokens and K 512, 128x128 tiles that fill the SMs' rounds): a persistent CTA an SM over
//   128x128 tiles, a producer warp and 8 consumer warps through a 5-stage TMA + mbarrier ring of 64 K values a stage
//   (persist_stage).
// - Smaller / narrower shapes: 2-CTA/SM warp-specialized 64x64 TMA kernel (35 KiB SMEM, ldmatrix.x4 A & B, 0 spills).
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"
#include "basalt/kernels/bf16_bits.hpp"

namespace basalt::prefill::q8 {
namespace {

constexpr int BK = 128, ST = 2;
constexpr int MAX_SEG = 3;

template <int BT, int BR>
constexpr int smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * (int) sizeof(float) + ST * 4 * BR * (int) sizeof(__half) + 2 * ST * 8;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct ScaleMaps {
    TmaDesc act, weight[MAX_SEG];
};

struct Seg {
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows;
    int w_sc_ld;
    int tile0;
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
    int zero;   // 0, unknown to the compiler: the persistent kernel's issue order (persist_stage)
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(m), "r"(k), "r"(r), "r"(su(b)) : "memory");
}
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// a warp's accumulators into the segment's output (Store, Add or StoreBF16): the lane's tokens are tok0 + t_off + 16 mt
// + (0, 8), its row pairs row0 + r_off + 8 mr, as the m16n8 mma lays them out
template <int MT, int MR>
__device__ __forceinline__ void store_tile(const Args& p, const Seg& seg, const float (&acc)[MT][MR][4], int tok0,
                                           int row0, int t_off, int r_off) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld +
                                                           r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(160, 2)
void gemm_64x64_ws_kernel(const __grid_constant__ Args p, const __grid_constant__ ScaleMaps scales) {
    constexpr int BT = 64, BR = 64, WT = 2, WR = 2;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* empty = full + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, 32 * WT * WR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    if (threadIdx.x < 32) {
        // The same completion event covers the code panels and every scale
        // used with them. The maps zero-fill the incomplete final K group.
        if (threadIdx.x == 0) {
            for (int kt = 0; kt < p.k_tiles; ++kt) {
                const int st = kt & 1;
                mb_wait(empty + st, 1u ^ ((kt >> 1) & 1u));
                mb_expect(full + st, (BT + BR) * BK + 4 * (BT * sizeof(float) + BR * sizeof(__half)));
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
                tma2d(asc + st * 4 * BT, &scales.act, tok0 * sizeof(float), kt * 4, full + st);
                tma2d(wsc + st * 4 * BR, &scales.weight[si], row0 * sizeof(__half), kt * 4, full + st);
            }
        }
        return;
    }

    const int tid = (int) threadIdx.x - 32;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};

    const auto stage = [&]<int NKS>(int st, unsigned ph) {
        mb_wait(full + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < MR; ++mr)
                ldsm2(b[mr][0], b[mr][1], su(ws + sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        // Return a credit from every reader before the producer reuses the scale planes.
        mb_arrive(empty + st);
    };

    for (int kt = 0; kt < full_kt; kt += 2) {
        const unsigned ph = (unsigned) ((kt / 2) & 1);
        stage.template operator()<4>(0, ph);
        if (kt + 1 < full_kt) stage.template operator()<4>(1, ph);
    }
    if (full_kt < p.k_tiles) {
        stage.template operator()<2>(full_kt & 1, (unsigned) ((full_kt / 2) & 1));
    }
    store_tile(p, seg, acc, tok0, row0, t_off, r_off);
}

// The large shapes: a persistent CTA an SM, looping over 128 x 128 output tiles (the token tiles of eight row tiles at
// a time). One producer warp streams 64-byte-swizzled TMA tiles of 64 K values (two Q8_0 blocks) of the activations and
// the weights through a PST-deep mbarrier ring and copies each stage's block scales beside them as fp32, laid out so a
// consumer lane reads its tokens' and its rows' scales of a block in four 16-byte loads. Eight consumer warps (2 token
// x 4 row warps, a 64 x 32 tile each) meet only the ring, never each other. A block's mma starts its int32 sums from
// kMmaBias (1.5 * 2^23), so a sum c lands in a float's mantissa and one FADD takes (float) c out exactly (|c| < 2^22: a
// block is at most 32 x 128 x 128). Every output still takes acc = fmaf((float) c, da * db, acc) block by block in K
// order from 0, as the 64 x 64 kernel does: the same bits wherever the tile lies. The scaling is several FP32
// instructions an mma, so a row of mmas waits for the scaling three rows back (Args::zero): the tensor pipe runs while
// the warp scales the rows before.
constexpr int PBK = 64, PST = 5, PBT = 128, PBR = 128;
constexpr int P_THREADS = (8 + 1) * 32;   // eight consumer warps and the producer warp
constexpr int P_ACT = PBT * PBK, P_WGT = PBR * PBK;
constexpr int P_STAGE = P_ACT + P_WGT + 2 * (PBT + PBR) * (int) sizeof(float);   // codes, then two blocks' scales
constexpr int P_SMEM = PST * P_STAGE + 2 * PST * 8;
static_assert(P_STAGE % 1024 == 0, "every stage's TMA tiles start on the swizzle's period");
static_assert(P_SMEM <= 99 * 1024, "the ring fits one SM's shared memory");

constexpr int kMmaBias = 0x4B400000;   // 1.5 * 2^23 as a float's bits

__device__ __forceinline__ unsigned sreg_tid() {
    unsigned v;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
    return v;
}

// the TMA 64-byte swizzle of a [rows][64] tile
__device__ __forceinline__ int sw64(int row, int byte) { return row * PBK + (byte ^ (((row >> 1) & 3) << 4)); }

// an mma of one block whose int32 sums start from kMmaBias: __int_as_float(c) - 1.5 * 2^23 is the sum, exactly
__device__ __forceinline__ void mma_s8_m(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMmaBias));
}
__device__ __forceinline__ float block_sum(int c) { return __int_as_float(c) - __int_as_float(kMmaBias); }

// With paired weights the eight warps are 4 x 2. A warp computes 32
// tokens by 32 gate and 32 up columns. Four consecutive lanes own a full
// 32-element quantization block for one token. The rounded BF16 values
// never leave registers. Use the same operation order as pack_bf16.
__device__ __forceinline__ void store_swiglu(const Args& p, const float (&acc)[2][8][4], int tok0,
                                             int row0, int lane) {
    const int cols = p.seg[0].rows, stride = (p.ntok + 127) & ~127;
    const unsigned mask = 15u << (lane & ~3);
    auto* codes = reinterpret_cast<int8_t*>(p.seg[0].dst);
    auto* scales = reinterpret_cast<float*>(codes + (int64_t) p.ntok * cols);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + (lane >> 2) + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float m = 0.f, v[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const float g = acc[mt][j][2 * h + u], y = acc[mt][j + 4][2 * h + u];
                    v[j][u] = kernels::f32_from_bf16(kernels::bf16_from_f32(g / (1.f + expf(-g)) * y));
                    m = fmaxf(m, fabsf(v[j][u]));
                }
            }
            m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
            m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
            const float d = m * (1.f / 127.f), id = m > 0.f ? 127.f / m : 0.f;
            store_act_scale<4>(scales + (int64_t) (row0 / 32) * stride, tk, p.ntok, stride, d);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto* pair = reinterpret_cast<char2*>(codes + (int64_t) tk * cols + row0 + j * 8 + 2 * (lane & 3));
                *pair = make_char2((signed char) __float2int_rn(v[j][0] * id), (signed char) __float2int_rn(v[j][1] * id));
            }
        }
    }
}

// CTA `cta` of `ncta` over the tiles cta, cta + ncta, ...; P_THREADS threads, `raw` the CTA's P_SMEM bytes of shared
// memory
template <bool Swi>
__device__ __forceinline__ void persist_stage(const Args& p, int cta, int ncta, unsigned char* raw) {
    const int tid = (int) threadIdx.x;
    constexpr int PWT = Swi ? 4 : 2, PWR = Swi ? 2 : 4;
    constexpr int WTOK = PBT / PWT, WROW = PBR / PWR, MT = WTOK / 16, MR = WROW / 8;
    constexpr int NJ = WTOK / 32, NJJ = WROW / 16;   // a lane's float4s of token scales, of row scales, a block
    static_assert(MT % 2 == 0 && MR % 2 == 0);

    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + PST * P_STAGE);
    unsigned long long* empty = full + PST;

    if (tid == 0) {
        for (int s = 0; s < PST; ++s) {
            mb_init(full + s, 1 + 32);   // the producer's expect_tx, then every producer lane once its scales are in
            mb_init(empty + s, 32 * PWT * PWR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int tiles = p.tok_tiles * p.total_tiles, ks = p.k_blocks >> 1;
    struct Tile {
        int si, row0, tok0;
    };
    // tile b: groups of eight row tiles, row tiles fastest inside a group, then its token tiles
    const auto tile_of = [&](int b) {
        constexpr int G = 8;
        const int gsz = G * p.tok_tiles, grp = b / gsz, rem = b - grp * gsz;
        const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
        const int rt = grp * G + rem % rg, tt = rem / rg;
        if constexpr (Swi) return Tile{0, rt * (PBR / 2), tt * PBT};
        int si = 0;
        for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
        return Tile{si, (rt - p.seg[si].tile0) * PBR, tt * PBT};
    };

    if (tid < 32) {
        // the producer: stage n of the CTA's tiles in ring slot n % PST; a lane's scales of the next stage are loaded
        // while it waits for that slot
        const int lane = tid;
        float4 ra[2];
        uint2 rw[2];
        const auto fetch = [&](const Tile& t, int s) {
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int64_t k = 2 * s + kb;
                ra[kb] = *reinterpret_cast<const float4*>(p.a_scale + k * p.a_sc_ld + t.tok0 + 4 * lane);
                const int si = Swi ? lane / 16 : t.si;
                rw[kb] = *reinterpret_cast<const uint2*>(p.seg[si].w_scale + k * p.seg[si].w_sc_ld + t.row0 +
                                                         4 * (Swi ? (lane & 15) : lane));
            }
        };
        int b = cta, s = 0;
        Tile t{};
        if (b < tiles) {
            t = tile_of(b);
            fetch(t, 0);
        }
        for (int n = 0; b < tiles; ++n) {
            const int st = n % PST;
            unsigned char* stage = raw + st * P_STAGE;
            mb_wait(empty + st, 1u ^ ((unsigned) (n / PST) & 1u));
            if (lane == 0) {
                mb_expect(full + st, P_ACT + P_WGT);
                tma2d(stage, &p.tm[0], s * PBK, t.tok0, full + st);
                tma2d(stage + P_ACT, &p.tm[1 + t.si], s * PBK, t.row0, full + st);
                if constexpr (Swi) tma2d(stage + P_ACT + P_WGT / 2, &p.tm[2], s * PBK, t.row0, full + st);
            }
            // token tk of block kb at float ((((kb * PWT + tk / WTOK) * NJ + tk % WTOK / 32) * 8 + tk % 8) * 4 +
            // tk / 8 % 4): a consumer lane's tokens (g + 16 mt + 8 h) of a block are NJ float4s. Row r at float
            // ((((kb * PWR + r / WROW) * NJJ + r % WROW / 16) * 4 + r / 2 % 4) * 4 + r % 2 + 2 * (r / 8 % 2)): its rows
            // NJJ float4s.
            float* sa = reinterpret_cast<float*>(stage + P_ACT + P_WGT);
            float* swr = sa + 2 * PBT;
            const int t4 = 4 * lane;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int ab =
                    ((((kb * PWT + t4 / WTOK) * NJ + (t4 % WTOK) / 32) * 8 + (t4 & 7)) << 2) + ((t4 >> 3) & 3);
                sa[ab] = ra[kb].x;
                sa[ab + 4] = ra[kb].y;
                sa[ab + 8] = ra[kb].z;
                sa[ab + 12] = ra[kb].w;
                const int wb = ((((kb * PWR + t4 / WROW) * NJJ + (t4 % WROW) / 16) * 4 + ((t4 >> 1) & 3)) << 2) +
                               ((t4 >> 3) & 1) * 2;
                *reinterpret_cast<float2*>(swr + wb) = __half22float2(*reinterpret_cast<const __half2*>(&rw[kb].x));
                *reinterpret_cast<float2*>(swr + wb + 4) = __half22float2(*reinterpret_cast<const __half2*>(&rw[kb].y));
            }
            mb_arrive(full + st);
            if (++s == ks) {
                s = 0;
                b += ncta;
                if (b < tiles) t = tile_of(b);
            }
            if (b < tiles) fetch(t, s);
        }
        return;
    }

    const int ctid = tid - 32;
    const int lane = ctid & 31, warp = ctid >> 5;
    const int wtk = warp / PWR, wrw = warp % PWR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    // ldsm4's four matrices of a pair of 8-row weight blocks: (block, k 0-15), (block, k 16-31), (block + 1, k 0-15),
    // (block + 1, k 16-31), so each block's B fragment is two adjacent registers
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2, q = lane & 3;

    int n = 0;
    for (int b = cta; b < tiles; b += ncta) {
        float acc[MT][MR][4] = {};
        for (int s = 0; s < ks; ++s, ++n) {
            const int st = n % PST;
            mb_wait(full + st, (unsigned) (n / PST) & 1u);
            const unsigned char* as = raw + st * P_STAGE;
            const unsigned char* ws = as + P_ACT;
            const float4* sa4 = reinterpret_cast<const float4*>(ws + P_WGT);
            const float4* sw4 = sa4 + PBT / 2;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                unsigned af[MT][4], bf[MR][2];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          su(as + sw64(wtk * WTOK + mt * 16 + a_row, kb * 32 + a_col)));
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2) {
                    const int r = Swi ? wrw * 32 + (m2 / 4) * 64 + (m2 % 4) * 8 : wrw * WROW + m2 * 8;
                    ldsm4(bf[m2][0], bf[m2][1], bf[m2 + 1][0], bf[m2 + 1][1],
                          su(ws + sw64(r + b_row, kb * 32 + b_col)));
                }
                // da[j]: tokens g + 32 j + (0, 8, 16, 24); db[j]: rows 2 q + 16 j + (0, 1, 8, 9)
                float4 da[NJ], db[NJJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) da[j] = sa4[((kb * PWT + wtk) * NJ + j) * 8 + g];
#pragma unroll
                for (int j = 0; j < NJJ; ++j) {
                    const int r = Swi ? (kb * 2 + j / 2) * PWR * 2 + wrw * 2 + (j & 1) : (kb * PWR + wrw) * NJJ + j;
                    db[j] = sw4[r * 4 + q];
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float da0 = (mt & 1) ? da[mt >> 1].z : da[mt >> 1].x;
                    const float da1 = (mt & 1) ? da[mt >> 1].w : da[mt >> 1].y;
                    // the issue order: row mt's mmas wait for row mt - 3's last FMA (one IMAD by a zero the compiler
                    // cannot see), so a warp scales the last rows' sums while the next row's mmas run, rather than
                    // issuing every mma of the step first and then idling the tensor pipe through the scaling
                    unsigned a[4] = {af[mt][0], af[mt][1], af[mt][2], af[mt][3]};
                    // The paired warp has two token rows. Carry the dependency from
                    // the other row, then from gate to up, without changing the input.
                    a[0] += __float_as_uint(acc[(mt + 1) % MT][MR - 1][3]) * (unsigned) p.zero;
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        if constexpr (Swi) {
                            if (mr == 4) a[0] += __float_as_uint(acc[mt][0][0]) * (unsigned) p.zero;
                        }
                        const float dbx = (mr & 1) ? db[mr >> 1].z : db[mr >> 1].x;
                        const float dby = (mr & 1) ? db[mr >> 1].w : db[mr >> 1].y;
                        int c[4];
                        mma_s8_m(c, a, bf[mr][0], bf[mr][1]);
                        acc[mt][mr][0] = fmaf(block_sum(c[0]), da0 * dbx, acc[mt][mr][0]);
                        acc[mt][mr][1] = fmaf(block_sum(c[1]), da0 * dby, acc[mt][mr][1]);
                        acc[mt][mr][2] = fmaf(block_sum(c[2]), da1 * dbx, acc[mt][mr][2]);
                        acc[mt][mr][3] = fmaf(block_sum(c[3]), da1 * dby, acc[mt][mr][3]);
                    }
                }
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            // Return a credit from every reader before the producer reuses the scale planes.
            mb_arrive(empty + st);
        }
        // the lane's place in the tile from the thread index read afresh, so no register holds it across the stages
        const int el = (int) sreg_tid() - 32, ew = el >> 5;
        const Tile t = tile_of(b);
        if constexpr (Swi)
            store_swiglu(p, acc, t.tok0 + (ew / PWR) * WTOK, t.row0 + (ew % PWR) * 32, el & 31);
        else
            store_tile(p, p.seg[t.si], acc, t.tok0, t.row0, (ew / PWR) * WTOK + ((el & 31) >> 2),
                       (ew % PWR) * WROW + 2 * (el & 3));
    }
}

__global__ __launch_bounds__(P_THREADS, 1)
void gemm_persist_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    persist_stage<false>(p, (int) blockIdx.x, (int) gridDim.x, raw);
}

__global__ __launch_bounds__(P_THREADS, 1)
void gemm_swiglu_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    persist_stage<true>(p, (int) blockIdx.x, (int) gridDim.x, raw);
}

template <bool Pad, bool Bf16 = false, bool Swi = false>
__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales,
                                               const float* __restrict__ up) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const int64_t i = r * ld + (k << 5) + idx;
    float4 v = *reinterpret_cast<const float4*>(x + i);
    if constexpr (Bf16) {
        float4 u{};
        if constexpr (Swi) u = *reinterpret_cast<const float4*>(up + i);
        const auto rounded = [](float g, float y) {
            if constexpr (Swi) g = g / (1.0f + expf(-g)) * y;
            return kernels::f32_from_bf16(kernels::bf16_from_f32(g));
        };
        v = {rounded(v.x, u.x), rounded(v.y, u.y), rounded(v.z, u.z), rounded(v.w, u.w)};
    }
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if constexpr (Pad) store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
    else if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    store_act_scale<32>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = []() -> EncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp)
            return nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows, int box_k, int64_t pitch = 0) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) (pitch ? pitch : cols)};
    const cuuint32_t box[2] = {(cuuint32_t) box_k, (cuuint32_t) box_rows}, es[2] = {1, 1};
    // Code panels use a K-wide swizzle. Scale panels have an explicit
    // byte pitch and are contiguous for direct FP32 and FP16 reads.
    const CUtensorMapSwizzle swz = pitch ? CU_TENSOR_MAP_SWIZZLE_NONE :
                                     box_k == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    const CUresult rc =
        f ? f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
          : CUDA_ERROR_NOT_FOUND;
    if (rc != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill q8: tensor map for [%lld x %lld] failed (rc=%d)", (long long) rows,
                           (long long) cols, (int) rc);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

void launch_small(const Args& p, cudaStream_t stream) {
    ScaleMaps sc{};
    tmap(&sc.act, p.a_scale, p.k_blocks, (int64_t) p.ntok * 4, 4, 64 * 4, (int64_t) p.a_sc_ld * 4);
    for (int i = 0; i < p.nseg; ++i) {
        const auto& s = p.seg[i];
        tmap(&sc.weight[i], s.w_scale, p.k_blocks, (int64_t) s.rows * 2, 4, 64 * 2, (int64_t) s.w_sc_ld * 2);
    }
    gemm_64x64_ws_kernel<<<p.total_tiles * p.tok_tiles, 160, smem_bytes<64, 64>(), stream>>>(p, sc);
}

// the SMs of the card the kernel runs on, which a persistent grid is sized by (core::plan_sms gives the planning
// card's, for work whose bits depend on the split; the route and the grid here leave the bits as they are)
int sm_count(int dev) {
    static std::atomic<int> cached[64];
    int v = dev >= 0 && dev < 64 ? cached[dev].load(std::memory_order_relaxed) : 0;
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        if (dev >= 0 && dev < 64) cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        const auto kernel = rows == act_scale_ld(rows) ? quantize_q8_planes_vec4_kernel<false>
                                                       : quantize_q8_planes_vec4_kernel<true>;
        kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols), nullptr);
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

bool pack_bf16(const float* x, const float* up, int64_t rows, int64_t cols, void* act, void* stream) {
    if (rows <= 0 || cols <= 0 || cols % 64 || ((uintptr_t) x | (uintptr_t) up | (uintptr_t) act) & 15) return false;
    const unsigned grid = (unsigned) ((rows * (cols >> 5) + 31) / 32);
    const auto kernel = up ? quantize_q8_planes_vec4_kernel<true, true, true> : quantize_q8_planes_vec4_kernel<true, true>;
    kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, cols, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols), up);
    ck("pack_bf16");
    return true;
}

void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 7) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        quantize_q8_planes_h4_kernel<<<(unsigned) (((nblocks + 3) / 4 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        quantize_q8_planes_h_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize_h");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t,
               void* stream) {
    if (rows <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: from_q8_0 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5, sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}

bool pack_swiglu(const Segment& gate, const Segment& up, int64_t cols, const void* act, int64_t rows,
                 void* packed, void* stream) {
    if (rows <= 960 || rows > 1024 || cols < 512 || cols % 128 || gate.rows != up.rows ||
        gate.rows <= 0 || gate.rows % PBR || !gate.w || !up.w || !gate.w_scales_t || !up.w_scales_t ||
        !act || !packed || act == packed ||
        (((uintptr_t) gate.w | (uintptr_t) up.w | (uintptr_t) gate.w_scales_t | (uintptr_t) up.w_scales_t |
          (uintptr_t) act | (uintptr_t) packed) & 15)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const int sms = sm_count(dev);
    const int tiles = (int) (gate.rows / (PBR / 2)), tokens = (int) ((rows + PBT - 1) / PBT);
    const int grid = tiles * tokens;
    if (grid < sms || 4 * grid < 3 * ((grid + sms - 1) / sms) * sms) return false;
    static std::atomic<bool> configured[64];
    if (!configured[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_swiglu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P_SMEM) != cudaSuccess)
            return false;
        configured[dev].store(true, std::memory_order_release);
    }
    Args p{};
    tmap(&p.tm[0], act, rows, cols, PBT, PBK);
    tmap(&p.tm[1], gate.w, gate.rows, cols, PBR / 2, PBK);
    tmap(&p.tm[2], up.w, up.rows, cols, PBR / 2, PBK);
    p.seg[0] = {reinterpret_cast<const __half*>(gate.w_scales_t), static_cast<float*>(packed), gate.rows,
                (int) gate.rows, (int) scale_plane_ld(gate.rows), 0};
    p.seg[1] = {reinterpret_cast<const __half*>(up.w_scales_t), nullptr, up.rows,
                (int) up.rows, (int) scale_plane_ld(up.rows), 0};
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, cols));
    p.nseg = 2;
    p.ntok = (int) rows;
    p.tok_tiles = tokens;
    p.total_tiles = tiles;
    p.k_blocks = (int) (cols / 32);
    p.a_sc_ld = (int) act_scale_ld(rows);
    gemm_swiglu_kernel<<<sms, P_THREADS, P_SMEM, (cudaStream_t) stream>>>(p);
    ck("gemm swiglu");
    return true;
}

static void gemm_impl(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                      void* stream, bool balance_tail) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols <= 0 || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    static std::atomic<bool> configured[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !configured[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(gemm_64x64_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<64, 64>());
        cudaFuncSetAttribute(gemm_persist_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P_SMEM);
        configured[dev].store(true, std::memory_order_release);
    }
    int tiles_128 = 0, tiles_64 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tiles_128 += (int) ((s.rows + 127) / 128);
        tiles_64 += (int) ((s.rows + 63) / 64);
    }
    const int tok_128 = (int) ((rows + 127) / 128);
    const int sms = sm_count(dev);
    // Compare the number of waves. The smaller tiles run two blocks per
    // SM. Avoid padding by an extra 64 tokens on partial prompt reads
    // unless the persistent blocks cut the number of waves in half.
    const int tiles_p = tok_128 * tiles_128, rounds = (tiles_p + sms - 1) / sms;
    const int tok_64 = (int) ((rows + 63) / 64);
    const int small_rounds = (tok_64 * tiles_64 + 2 * sms - 1) / (2 * sms);
    const bool filled = tiles_p >= sms && 4 * tiles_p >= 3 * rounds * sms;
    const bool partial = rows >= 128 && rows < 1020 && w_cols % 128 == 0 &&
                         (small_rounds >= 2 * rounds || (tok_64 == 2 * tok_128 && filled));
    const bool use_128 = w_cols >= 512 && ((rows >= 1020 && filled) || partial);
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;

    const int box_k = use_128 ? PBK : BK;
    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, bt, box_k);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, br, box_k);
        p.seg[i] = {reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + br - 1) / br);
    }
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    p.zero = 0;
    // Fill complete rounds with 128x128 tiles. A sparsely occupied last
    // round can run in a single wave of 64x64 tiles (two CTAs per SM).
    // Split only on a whole weight tile. Both launches share all K blocks,
    // the weight scale pitch, activation planes and destination stride.
    if (balance_tail && use_128 && nseg == 1 && epi == Epilogue::Store && tok_128 == 8 && tok_64 == 16 &&
        seg[0].rows % PBR == 0 && w_cols % BK == 0 && rounds > 1) {
        const int main_tiles = (rounds - 1) * sms / tok_128;
        const int offset = main_tiles * PBR;
        const int left = (int) seg[0].rows - offset;
        if (main_tiles > 0 && left > 0 && (left / 64) * tok_64 <= 2 * sms) {
            p.total_tiles = main_tiles;
            gemm_persist_kernel<<<std::min(main_tiles * tok_128, sms), P_THREADS, P_SMEM, (cudaStream_t) stream>>>(p);
            ck("gemm main");

            p.total_tiles = left / 64;
            p.tok_tiles = tok_64;
            p.seg[0].w_scale += offset;
            p.seg[0].dst += offset;
            p.seg[0].rows = left;
            tmap(&p.tm[0], act, rows, w_cols, 64, BK);
            tmap(&p.tm[1], seg[0].w + offset * w_cols, left, w_cols, 64, BK);
            launch_small(p, (cudaStream_t) stream);
            ck("gemm tail");
            return;
        }
    }
    const unsigned grid = (unsigned) (p.tok_tiles * p.total_tiles);
    if (use_128) {
        gemm_persist_kernel<<<std::min<unsigned>(grid, (unsigned) sms), P_THREADS, P_SMEM, (cudaStream_t) stream>>>(p);
    } else {
        launch_small(p, (cudaStream_t) stream);
    }
    ck("gemm");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    gemm_impl(seg, nseg, w_cols, act, rows, epi, stream, false);
}

void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream, bool balance_tail) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst};
    gemm_impl(&s, 1, w_cols, act, rows, epi, stream, balance_tail);
}

}  // namespace basalt::prefill::q8
