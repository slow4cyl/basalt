#pragma once
#include <math_constants.h>
// Included beside mx_mmvq_stage in native_mmvq_mx.cu. One 262144 x 3072 matrix.
// Approximate with a signed four-bit dot, then refine survivors with the sign
// of each residual. For each approximation a, use Cauchy-Schwarz with diagonal
// D derived from the output norm: |(w-a)x| <= ||(w-a)D|| * ||D^-1 x||.
// Use 0.05% inflation per norm, 0.1% of the full dot bound and a 0.01 logit
// margin for rounding. A native dot on block winners lower-bounds the peak.
// Discard strictly below the floor only. All survivors use the original
// MXFP8 codes and native reduction. The sampler retains its original settings.
namespace basalt::kernels::smallhead {
constexpr int N = 262144, K0 = 3072, Groups = K0 / 32, Seeds = 128, RankSeeds = 256;
constexpr int Tile = 8192, Tiles = N / Tile;
constexpr int words = 237 * (1 << 18) / Tiles;
// 8192 complete native rows per tile. Unused residual space is tile-local.
// Scale stores direction, 4 exponent bits and a 3-bit step. Its step lies
// between 32 and 56 in E4M3 code units, before the shared UE8M0 scale.
struct Storage {
    uint2 codes[Tile / 16][Groups][32];
    uint16_t scale[Tile / 16][Groups][8];
    unsigned extra[Tile][Groups];
    float radius[Tile], radius2[Tile];
    uint16_t offset[Tile][Groups];
    unsigned base[Tile], data[words];
};
static_assert(sizeof(Storage) == long(3168) * Tile);
// For each step, signed nibble and residual sign, store the lowest sorted
// E4M3 byte plus the number of extra bits in the high byte. Signed zeros
// have distinct adjacent indices. The packer verifies every code fits.
__device__ __constant__ unsigned short interval[7 * 32] = {
    769,  7,    8,   9,   10,  11,  12,   13,   14,   271,  273,  275,  277, 535, 539, 799, 1831, 1919, 984,  736,  740,
    488,  490,  492, 494, 240, 241, 242,  243,  244,  245,  1270, 769,  6,   7,   8,   9,   10,   11,   12,   13,   270,
    272,  274,  276, 534, 538, 798, 1830, 1919, 985,  993,  742,  745,  492, 494, 240, 497, 243,  244,  245,  246,  247,
    1016, 513,  5,   6,   0,   7,   264,  10,   11,   12,   269,  15,   528, 275, 533, 792, 797,  1829, 1919, 986,  994,
    743,  746,  493, 495, 241, 498, 244,  245,  246,  503,  0,    1017, 513, 4,   5,   6,   0,    7,    264,  10,   11,
    268,  14,   527, 274, 532, 791, 796,  1828, 1919, 987,  995,  489,  747, 750, 241, 242, 499,  245,  502,  248,  0,
    249,  1018, 257, 3,   4,   5,   0,    6,    7,    264,  10,   267,  13,  270, 528, 531, 790,  795,  1827, 1919, 988,
    996,  745,  748, 495, 497, 243, 500,  246,  503,  0,    249,  250,  763, 1,   2,   3,   4,    5,    6,    0,    263,
    9,    266,  268, 14,  527, 530, 534,  794,  1826, 1919, 989,  997,  746, 749, 241, 498, 244,  501,  503,  0,    249,
    250,  251,  764, 0,   1,   2,   3,    4,    5,    6,    7,    8,    265, 267, 269, 271, 529,  533,  793,  1825, 1919,
    990,  998,  747, 750, 497, 499, 245,  502,  248,  249,  250,  251,  252, 509,
};
// Align activation groups for vectorized loads in adjacent eight-column passes.
struct alignas(128) Temp {
    uint2 x[Groups][8][4];
    float2 d[Groups][4];
    float xnorm[8], cut[8];
    int sample[8][RankSeeds];
    float exact[8][RankSeeds];
    int count, list[N];
    int refined, chosen[N];
    int x32[8][8][Groups];
    float micro[8][Groups];
};
__device__ float sh_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffU, x, i);
    return x;
}
__device__ float sh_max(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffU, x, i));
    return x;
}
__device__ float axis(const float* f, int k) {
    // Both sides use the very same positive diagonal. It need not be fitted.
    return fminf(4.f, fmaxf(.2f, .5f * fabsf(f[k])));
}
struct PackCount {
    unsigned used, invalid;
};
__device__ half2 decode_scale(unsigned bits) {
    unsigned enc = ((bits & 0x007f007f) << 7) | ((bits & 0x00800080) << 8);
    return __halves2half2(__ushort_as_half(enc & 65535), __ushort_as_half(enc >> 16));
}
__device__ unsigned scale_byte(const Storage* m, int r, int g) { return (m->scale[r / 16][g][r & 7] >> (r & 8)) & 255; }
__device__ unsigned code_index(const Storage* m, int r, int g, int lane) {
    const uint2 p = m->codes[r / 16][g][(r & 7) * 4 + ((lane >> 2) & 3)];
    unsigned u = (r & 8) ? p.y : p.x;
    return ((u >> (8 * (lane & 3) + ((lane >> 2) & 4))) & 15) ^ 8;
}
// One block owns a vocabulary row. Compute error radii, group bit offsets
// and a word-aligned residual region. The second pass checks capacity before
// writing bits. Even an unsupported tile must be safe during inspection.
__global__ void make(const uint8_t* w, const float* norm, Storage* out, PackCount* used) {
    int r = blockIdx.x, i = threadIdx.x, l = i & 31;
    float z = 0, ww = 0, z2 = 0;
    __shared__ unsigned short nbits[Groups];
    for (int k = i; k < K0; k += 128) {
        const uint8_t* block = w + (size_t)r * 3168 + (k >> 7) * 132;
        uint8_t scale = block[(k >> 5) & 3];
        uint8_t code = block[4 + (k & 127)];
        float v = __half2float(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3));
        if ((code & 127) == 127 || scale < 108 || scale > 122 || !isfinite(norm[k])) {
            v = 0;
            scale = 114;
            atomicOr(&used->invalid, 1u);
        }
        float p = sh_max(v), n = sh_max(-v);
        unsigned flip = p > n ? 128u : 0u;
        int m = min(6, max(0, __float2int_rd(fmaxf(p, n) / 32.f + .5f) - 8));
        float step = float(32 + 4 * m) * (flip ? -1.f : 1.f);
        int q = min(7, max(-8, __float2int_rd(v / step + .5f)));
        int up = step > 0 ? v >= step * q : v <= step * q;
        unsigned signs = __ballot_sync(0xffffffffU, up);
        unsigned tab = interval[32 * m + (q + 8) * 2 + up], bits = tab >> 8;
        unsigned len = __reduce_add_sync(0xffffffffU, bits);
        int j = k >> 5;
        if (!l) {
            auto* dst = reinterpret_cast<uint8_t*>(&out->scale[r / 16][j][r & 7]);
            dst[(r >> 3) & 1] = uint8_t(flip | ((scale - 107) << 3) | m);
            nbits[j] = len;
            out->extra[r][j] = signs;
        }
        int hi = __shfl_xor_sync(0xffffffffU, q, 16);
        if (l < 16) {
            uint2* pair = &out->codes[r / 16][j][(r & 7) * 4 + l / 4];
            reinterpret_cast<uint8_t*>(pair)[4 * ((r >> 3) & 1) + (l & 3)] = (q & 15) | ((hi & 15) << 4);
        }
        float a = axis(norm, k) * mxmma::ue8m0_f32(scale);
        float e = (v - step * q) * a;
        float e2 = e - (up ? .25f : -.25f) * step * a;
        z2 += e2 * e2;
        z += e * e;
        ww += (v * a) * (v * a);
    }
    z = sh_sum(z);
    ww = sh_sum(ww);
    z2 = sh_sum(z2);
    __shared__ float3 p[4];
    if (!l) p[i / 32] = make_float3(z, ww, z2);
    __syncthreads();
    if (i < 32) {
        unsigned size = 0;
#pragma unroll
        for (int j = 0; j < Groups; j += 32) {
            unsigned bits = nbits[j + i], pref = bits;
#pragma unroll
            for (int b = 1; b < 32; b *= 2) {
                unsigned t = __shfl_up_sync(0xffffffffU, pref, b);
                if (i >= b) pref += t;
            }
            out->offset[r][j + i] = size + pref - bits;
            size += __shfl_sync(0xffffffffU, pref, 31);
        }
        if (i == 0) {
            float a = 0, b = 0, c = 0;
            for (auto t : p) {
                a += t.x;
                b += t.y;
                c += t.z;
            }
            out->radius2[r] = 1.0005f * sqrtf(c) + .001f * sqrtf(b);
            out->radius[r] = 1.0005f * sqrtf(a) + .001f * sqrtf(b);
            out->base[r] = atomicAdd(&used->used, (size + 31) >> 5);
        }
    }
}
__device__ int prefix(int len, int lane) {
    int x = len;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        int a = __shfl_up_sync(0xffffffffU, x, j);
        if (lane >= j) x += a;
    }
    return x - len;
}
__global__ void pack_bits(const uint8_t* w, Storage* m, PackCount* used) {
    int r = blockIdx.x / 12, g = (blockIdx.x % 12) * 8 + threadIdx.x / 32, l = threadIdx.x & 31;
    unsigned desc = scale_byte(m, r, g);
    unsigned info = interval[32 * (desc & 7) + 2 * code_index(m, r, g, l) + ((m->extra[r][g] >> l) & 1)], len = info >> 8;
    unsigned start = m->offset[r][g] + prefix(len, l);
    unsigned at = m->base[r] + (start >> 5), b = start & 31;
    unsigned code = w[r * 3168 + (g / 4) * 132 + 4 + 32 * (g & 3) + l] ^ (desc & 128);
    unsigned v = (code & 128 ? 255 - code : 128 + code) - (info & 255);
    if (v >= (1u << len) || at + 1 >= words || !(info & 255)) {
        atomicOr(&used->invalid, 2u);
        return;
    }
    if (v) atomicOr(&m->data[at], v << b);
    if (b + len > 32) atomicOr(&m->data[at + 1], v >> (32 - b));
}
__device__ void unpack(const Storage* m, int r, int g, int l, uint8_t* w, const int* tab = nullptr) {
    unsigned desc = scale_byte(m, r, g);
    unsigned idx = 32 * (desc & 7) + 2 * code_index(m, r, g, l) + ((m->extra[r][g] >> l) & 1);
    unsigned info = tab ? tab[idx] : interval[idx], len = info >> 8;
    unsigned start = m->offset[r][g] + prefix(len, l);
    unsigned at = m->base[r] + (start >> 5);
    unsigned word = __funnelshift_r(m->data[at], m->data[at + 1], start & 31);
    unsigned ord = (info & 255) + (word & ((1U << len) - 1));
    uint8_t* p = w + (g / 4) * 132;
    p[4 + 32 * (g & 3) + l] = uint8_t((ord < 128 ? 255 - ord : ord - 128) ^ (desc & 128));
    if (!l) p[g & 3] = uint8_t(107 + ((desc >> 3) & 15));
}
__global__ void expand(const Storage* m, uint8_t* w) {
    int r = blockIdx.x / 12, g = (blockIdx.x % 12) * 8 + threadIdx.x / 32;
    unpack(m, r, g, threadIdx.x & 31, w + r * 3168);
}
struct QBlock {
    half2 ds;
    int8_t q[32];
};
static_assert(sizeof(QBlock) == 36);
__global__ void prep(const QBlock* src, const float* norm, Temp* buf, int n) {
    int col = blockIdx.x, i = threadIdx.x;
    const QBlock* x = src + Groups * (col < n ? col : 0);
    float v = 0;
    for (int k = i; k < K0; k += 256) {
        float d = __low2float(x[k / 32].ds);
        float val = float(x[k / 32].q[k & 31]) * d / axis(norm, k);
        v += val * val;
    }
    __shared__ float partial[8];
    v = sh_sum(v);
    if (!(i & 31)) partial[i / 32] = v;
    if (!col && !i) {
        buf->count = 0;
        buf->refined = 0;
    }
    for (int k = i; k < Groups * 4; k += 256) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(x[k / 4].q);
        buf->x32[col][k & 3][k / 4] = int(q[k & 3]);
        buf->x32[col][4 + (k & 3)][k / 4] = int(q[4 + (k & 3)]);
        buf->x[k / 4][col][k & 3] = make_uint2(q[k & 3], q[4 + (k & 3)]);
    }
    if (i < Groups) buf->micro[col][i] = __low2float(x[i].ds) * .25f;
    if (i < Groups) reinterpret_cast<float*>(buf->d[i])[col] = __low2float(x[i].ds) * .0625f;
    __syncthreads();
    if (!i) {
        float a = 0;
        for (auto s : partial) a += s;
        buf->xnorm[col] = isfinite(a) ? 1.0005f * sqrtf(a) : CUDART_INF_F;
    }
}
template <int WPB, int Cols>
__global__ void __launch_bounds__(WPB * 32)
    project(const Storage* __restrict__ m, const Temp* __restrict__ x, float* __restrict__ y, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int i = threadIdx.x, b = blockIdx.x % (Tile / 16), w = i / 32, l = i & 31, g = l / 4, t = l & 3;
    m += blockIdx.x / (Tile / 16);
    // Each integer MMA already produces eight columns. Keep the small
    // reduction on short calls and fill every column for wider windows.
    constexpr int pairs = Cols / 2;
    float f[4] = {};
#pragma unroll
    for (int k = w; k < Groups; k += WPB) {
        const uint2 p = m->codes[b][k][l];
        const unsigned z = m->scale[b][k][g];
        const unsigned bits = (z & 0xff) | ((z & 0xff00) << 8);
        float2 d = __half22float2(decode_scale(bits));
        const float2 e = x->d[k][t & (pairs - 1)];
        const uint2 q = x->x[k][g & (Cols - 1)][t];
        constexpr unsigned mask = 0xf0f0f0f0u;
        int r[4];
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
            : "r"((p.x << 4) & mask), "r"((p.y << 4) & mask), "r"(p.x & mask), "r"(p.y & mask), "r"(q.x), "r"(q.y));
        f[0] = __fmaf_rn(float(r[0]), d.x * e.x, f[0]);
        f[1] = __fmaf_rn(float(r[1]), d.x * e.y, f[1]);
        f[2] = __fmaf_rn(float(r[2]), d.y * e.x, f[2]);
        f[3] = __fmaf_rn(float(r[3]), d.y * e.y, f[3]);
    }
    __shared__ float4 partial[WPB][8 * pairs];
    if (t < pairs) partial[w][pairs * g + t] = make_float4(f[0], f[1], f[2], f[3]);
    __syncthreads();
    if (i < 8 * pairs) {
        float4 a = partial[0][i];
#pragma unroll
        for (int j = 1; j < WPB; ++j) {
            float4 b0 = partial[j][i];
            a.x += b0.x;
            a.y += b0.y;
            a.z += b0.z;
            a.w += b0.w;
        }
        int c = 2 * (i % pairs), r = 16 * blockIdx.x + i / pairs;
        if (c < n) {
            y[c * N + r] = a.x;
            y[c * N + r + 8] = a.z;
        }
        if (c + 1 < n) {
            y[(c + 1) * N + r] = a.y;
            y[(c + 1) * N + r + 8] = a.w;
        }
    }
#else
    __trap();
#endif
}
__global__ void choose(const float* y, Temp* buf) {
    int b = blockIdx.x, r = blockIdx.y, t = threadIdx.x, first = b * (N / Seeds);
    float best = -CUDART_INF_F;
    int id = first;
#pragma unroll
    for (int j = first + t; j < first + (N / Seeds); j += 256) {
        float v = y[N * r + j];
        if (v > best) {
            best = v;
            id = j;
        }
    }
    __shared__ float2 part[8];
    float m = sh_max(best);
    unsigned win = __ballot_sync(0xffffffffU, best == m);
    if ((t & 31) == __ffs(win) - 1) part[t / 32] = make_float2(m, float(id));
    __syncthreads();
    if (!t) {
        float2 a = part[0];
        for (int j = 1; j < 8; ++j)
            if (part[j].x > a.x) a = part[j];
        buf->sample[r][b] = int(a.y);
    }
}
// Nearby IDs often compete for the same shortlist. For k > 1 take the
// best approximation in each residue class. A CTA handles eight classes
// so the loads within each sector remain adjacent. Each seed is unique.
__global__ void interleaved(const float* y, Temp* buf) {
    const int r = blockIdx.y, t = threadIdx.x, lane = t & 7;
    const int residue = blockIdx.x * 8 + lane;
    const int first = (t >> 3) * RankSeeds + residue;
    float peak = -CUDART_INF_F;
    int id = first;
#pragma unroll 8
    for (int j = first; j < N; j += RankSeeds * 32) {
        const float v = y[N * r + j];
        if (v > peak) {
            peak = v;
            id = j;
        }
    }
#pragma unroll
    for (int off = 16; off >= 8; off /= 2) {
        const float v = __shfl_xor_sync(0xffffffffu, peak, off);
        const int other = __shfl_xor_sync(0xffffffffu, id, off);
        if (v > peak) {
            peak = v;
            id = other;
        }
    }
    __shared__ float2 part[8][8];
    if ((t & 31) < 8) part[t >> 5][lane] = make_float2(peak, float(id));
    __syncthreads();
    if (t < 8) {
        float2 best = part[0][t];
#pragma unroll
        for (int i = 1; i < 8; ++i)
            if (part[i][t].x > best.x) best = part[i][t];
        buf->sample[r][residue] = int(best.y);
    }
}

// Each seed is from a disjoint group. The kth greatest of these exact
// scores lower-bounds the kth greatest vocabulary score, even on ties.
// No changes to the actual top-k, nucleus, temperature or correction order.
__global__ void ranked_threshold(Temp* buf, int k) {
    const int c = blockIdx.x, i = threadIdx.x;
    __shared__ float tile[RankSeeds];
    float v = buf->exact[c][i];
    if (__syncthreads_or(!isfinite(v))) {
        if (!i) buf->cut[c] = -CUDART_INF_F;
        return;
    }
#pragma unroll
    for (int size = 2; size <= RankSeeds; size *= 2) {
#pragma unroll
        for (int step = size / 2; step; step /= 2) {
            float other;
            if (step >= 32) {
                tile[i] = v;
                __syncthreads();
                other = tile[i ^ step];
                __syncthreads();
            } else {
                other = __shfl_xor_sync(0xffffffffu, v, step);
            }
            const bool high = ((i & size) == 0) == ((i & step) == 0);
            v = high ? fmaxf(v, other) : fminf(v, other);
        }
    }
    if (i == k - 1) buf->cut[c] = v - .01f;
}

__global__ void threshold(Temp* buf, float min_p) {
    int c = blockIdx.x, t = threadIdx.x;
    float v = buf->exact[c][t];
    float m = sh_max(v);
    __shared__ float peaks[4];
    if (!(t & 31)) peaks[t / 32] = m;
    __syncthreads();
    if (!t) {
        float x = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
        buf->cut[c] = isfinite(x) ? x + logf(min_p) - .01f : -CUDART_INF_F;
    }
}
__global__ void filter(const Storage* __restrict__ m, float* y, Temp* buf, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float d = m[i / Tile].radius[i % Tile];
    bool live = false;
#pragma unroll
    for (int c = 0; c < 8; ++c)
        if (c < n) {
            float v = y[c * N + i];
            live |= !(v + d * buf->xnorm[c] < buf->cut[c]);
        }
    if (!live)
        for (int c = 0; c < n; ++c) y[c * N + i] = -CUDART_INF_F;
    unsigned mask = __ballot_sync(0xffffffffU, live);
    if (!mask) return;
    int start = (threadIdx.x & 31) == 0 ? atomicAdd(&buf->count, __popc(mask)) : 0;
    start = __shfl_sync(0xffffffffU, start, 0);
    if (live) buf->list[start + __popc(mask & ((1u << (threadIdx.x & 31)) - 1))] = i;
}
__global__ void take(const Storage* m, const int32_t* ids, uint8_t* w) {
    int r = blockIdx.x / 12, g = (blockIdx.x % 12) * 8 + threadIdx.x / 32;
    int j = ids[r];
    unpack(m + j / Tile, j % Tile, g, threadIdx.x & 31, w + r * 3168);
}
// Reuse the solo window score arena before a new forward. A complete
// transform fits in less than the 32 MiB reserved for the full logits.
static_assert(sizeof(Storage) + sizeof(PackCount) * Tiles < 32u * 1024 * 1024);
static_assert(sizeof(Temp) + size_t(16) * N * 4 < 32u * 1024 * 1024);
inline bool layout(uint8_t* raw, const float* norm, void* scratch, bool encode, bool dry, cudaStream_t s, PackCount* out) {
    auto* tmp = static_cast<Storage*>(scratch);
    auto* status = reinterpret_cast<PackCount*>(tmp + 1);
    if (encode && cudaMemsetAsync(status, 0, sizeof(PackCount) * Tiles, s) != cudaSuccess) return false;
    for (int i = 0; i < Tiles; ++i) {
        uint8_t* cur = raw + i * sizeof(Storage);
        if (encode) {
            make<<<Tile, 128, 0, s>>>(cur, norm, tmp, status + i);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemsetAsync(tmp->data, 0, sizeof(tmp->data), s) != cudaSuccess) return false;
            pack_bits<<<Tile * 12, 256, 0, s>>>(cur, tmp, status + i);
        } else {
            expand<<<Tile * 12, 256, 0, s>>>(reinterpret_cast<const Storage*>(cur), reinterpret_cast<uint8_t*>(tmp));
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        if (!dry && cudaMemcpyAsync(cur, tmp, sizeof(Storage), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
    }
    if (encode && cudaMemcpyAsync(out, status, sizeof(PackCount) * Tiles, cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return false;
    return cudaStreamSynchronize(s) == cudaSuccess;
}
template <int Ncol>
__global__ void __launch_bounds__(256) refine(const Storage* __restrict__ m, float* __restrict__ y, Temp* __restrict__ buf, int n = Ncol) {
    const int i = threadIdx.x, l = i & 31;
    const int count = buf->count;
    for (int r = int(blockIdx.x) * 8 + i / 32; r < count; r += 8 * int(gridDim.x)) {
        const int id = buf->list[r], local = id % Tile;
        const Storage* table = m + id / Tile;
        float acc[Ncol] = {};
#pragma unroll
        for (int k = l; k < Groups; k += 32) {
            unsigned b = table->extra[local][k], s = scale_byte(table, local, k);
            float d = __half2float(__ushort_as_half(((s & 127) << 7) | ((s & 128) << 8)));
            int dot[Ncol] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned q = (((b >> (4 * j)) & 15) * 0x00408102u) & 0x02020202u;
                int sign = int((q + 0x7f7f7f7fu) ^ 0x80808080u);
#pragma unroll
                for (int c = 0; c < Ncol; ++c) dot[c] = __dp4a(sign, buf->x32[c][j][k], dot[c]);
            }
#pragma unroll
            for (int c = 0; c < Ncol; ++c) acc[c] = __fmaf_rn(float(dot[c]), d * buf->micro[c][k], acc[c]);
        }
        bool live = false;
#pragma unroll
        for (int c = 0; c < Ncol; ++c) {
            float correction = sh_sum(acc[c]);
            if (l == 0 && (Ncol <= 4 || c < n)) {
                float v = y[c * N + id] + correction;
                live |= !(v + table->radius2[local] * buf->xnorm[c] < buf->cut[c]);
                y[c * N + id] = -CUDART_INF_F;
            }
        }
        if (l == 0 && live) buf->chosen[atomicAdd(&buf->refined, 1)] = id;
    }
}
// Decode just the candidate rows into shared memory. The same native
// arithmetic handles the initial lower bound and the final surviving union.
// A block still emits the original eight-row MMA, but only decodes one, two,
// four or eight unique rows. Unused lanes reference the same shared data.
// This limits serial unpack work when too few output rows span the GPU.
template <bool SeedsOnly>
__global__ void __launch_bounds__(512)
    restore(const Storage* __restrict__ w, const uint32_t* __restrict__ x, float* __restrict__ y, Temp* buf, int n) {
    __shared__ float p[8 * 8 * 17], out[8 * 8];
    __shared__ int ids[8], tab[224];
    __shared__ __align__(16) uint8_t raw[8 * 3168];
    const int count = SeedsOnly ? n : buf->refined, t = threadIdx.x;
    const int stride = SeedsOnly || count <= 384 ? 1 : count <= 768 ? 2 : count <= 1536 ? 4 : 8;
    if (int(blockIdx.x) * stride >= count) return;
    const int* list = SeedsOnly ? buf->sample[blockIdx.y] : buf->chosen;
    if (t < 224) tab[t] = interval[t];
    for (int i = blockIdx.x * stride; i < count; i += gridDim.x * stride) {
        if (t < stride) ids[t] = list[i + t < count ? i + t : i];
        __syncthreads();
#pragma unroll 1
        for (int b = t / 32; b < stride * Groups; b += 16) {
            int j = b / Groups;
            unpack(w + ids[j] / Tile, ids[j] % Tile, b - j * Groups, t & 31, raw + j * 3168, tab);
        }
        __syncthreads();
        mx_mmvq_stage<46, 1, 16, false, 8, false, false, false, false, true>(
            raw, x + blockIdx.y * Groups * 9, out, K0, SeedsOnly ? 1 : n, Groups * 9, 8, 0, 0, t, p,
            nullptr, 0.f, stride - 1);
        __syncthreads();
        if constexpr (SeedsOnly) {
            if (t == 0) buf->exact[blockIdx.y][i] = out[0];
        } else {
            if (t < n * 8 && (t & 7) < stride && i + (t & 7) < count) y[N * (t / 8) + ids[t & 7]] = out[t];
        }
        __syncthreads();
    }
}

// Read each 16-row weight tile once for either two or four groups of eight inputs.
// The widest pass reuses each group for both adjacent output tiles.
// Keep the order of each group's small dot products and eight-way reduction intact.
template <int Parts>
__device__ __forceinline__ void project_rows(const Storage* __restrict__ m, const Temp* __restrict__ x,
                                             float* __restrict__ y, int block, int i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Span = Parts == 4 ? 2 : 1;
    const int tile = block * Span;
    const int b = tile % (Tile / 16), w = i / 32, l = i & 31, g = l / 4, t = l & 3;
    m += tile / (Tile / 16);
    float f[Span][Parts][4] = {};
#pragma unroll 1
    for (int k = w; k < Groups; k += 8) {
        float2 e[Parts];
        uint2 q[Parts];
#pragma unroll
        for (int part = 0; part < Parts; ++part) {
            e[part] = x[part].d[k][t];
            q[part] = x[part].x[k][g][t];
        }
#pragma unroll
        for (int side = 0; side < Span; ++side) {
            const uint2 p = m->codes[b + side][k][l];
            const unsigned z = m->scale[b + side][k][g];
            const unsigned bits = (z & 0xff) | ((z & 0xff00) << 8);
            const float2 d = __half22float2(decode_scale(bits));
#pragma unroll
            for (int part = 0; part < Parts; ++part) {
                constexpr unsigned mask = 0xf0f0f0f0u;
                int r[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                    : "r"((p.x << 4) & mask), "r"((p.y << 4) & mask), "r"(p.x & mask), "r"(p.y & mask), "r"(q[part].x), "r"(q[part].y));
                f[side][part][0] = __fmaf_rn(float(r[0]), d.x * e[part].x, f[side][part][0]);
                f[side][part][1] = __fmaf_rn(float(r[1]), d.x * e[part].y, f[side][part][1]);
                f[side][part][2] = __fmaf_rn(float(r[2]), d.y * e[part].x, f[side][part][2]);
                f[side][part][3] = __fmaf_rn(float(r[3]), d.y * e[part].y, f[side][part][3]);
            }
        }
    }
    __shared__ float4 partial[Span * Parts][8][32];
#pragma unroll
    for (int side = 0; side < Span; ++side) {
#pragma unroll
        for (int part = 0; part < Parts; ++part)
            partial[side * Parts + part][w][l] = make_float4(f[side][part][0], f[side][part][1], f[side][part][2], f[side][part][3]);
    }
    __syncthreads();
    if (w < Span * Parts) {
        float4 a = partial[w][0][l];
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            const float4 s = partial[w][j][l];
            a.x += s.x;
            a.y += s.y;
            a.z += s.z;
            a.w += s.w;
        }
        const int c = 8 * (w % Parts) + 2 * t, r = 16 * (tile + w / Parts) + g;
        y[c * N + r] = a.x;
        y[c * N + r + 8] = a.z;
        y[(c + 1) * N + r] = a.y;
        y[(c + 1) * N + r + 8] = a.w;
    }
#else
    __trap();
#endif
}

template <int Parts>
__global__ void __launch_bounds__(256, 3)
    project_many(const Storage* __restrict__ m, const Temp* __restrict__ x, float* __restrict__ y) {
    project_rows<Parts>(m, x, y, blockIdx.x, threadIdx.x);
}

inline void finish(const Storage* m, const uint8_t* x, float* y, Temp* buf, int n, int rank, cudaStream_t stream) {
    if (rank > 1) {
        interleaved<<<dim3(RankSeeds / 8, n), 256, 0, stream>>>(y, buf);
        restore<true><<<dim3(RankSeeds, n), 512, 0, stream>>>(m, reinterpret_cast<const uint32_t*>(x), nullptr, buf, RankSeeds);
        ranked_threshold<<<n, RankSeeds, 0, stream>>>(buf, rank);
    } else {
        choose<<<dim3(Seeds, n), 256, 0, stream>>>(y, buf);
        restore<true><<<dim3(Seeds, n), 512, 0, stream>>>(m, reinterpret_cast<const uint32_t*>(x), nullptr, buf, Seeds);
        threshold<<<n, Seeds, 0, stream>>>(buf, rank == 1 ? 1.f : .005f);
    }
    filter<<<N / 256, 256, 0, stream>>>(m, y, buf, n);
    if (n == 1) refine<1><<<768, 256, 0, stream>>>(m, y, buf);
    if (n == 2) refine<2><<<768, 256, 0, stream>>>(m, y, buf);
    if (n == 3) refine<3><<<768, 256, 0, stream>>>(m, y, buf);
    if (n == 4) refine<4><<<768, 256, 0, stream>>>(m, y, buf);
    if (n > 4) refine<8><<<768, 256, 0, stream>>>(m, y, buf, n);
    restore<false><<<768, 512, 0, stream>>>(m, reinterpret_cast<const uint32_t*>(x), y, buf, n);
}

template <int WPB>
inline void run(const Storage* m, const float* norm, const uint8_t* x, float* y, Temp* buf, int n, int rank,
                cudaStream_t stream) {
    prep<<<n > 4 ? 8 : 4, 256, 0, stream>>>(reinterpret_cast<const QBlock*>(x), norm, buf, n);
    if (n <= 4)
        project<WPB, 4><<<N / 16, WPB * 32, 0, stream>>>(m, buf, y, n);
    else
        project<WPB, 8><<<N / 16, WPB * 32, 0, stream>>>(m, buf, y, n);
    finish(m, x, y, buf, n, rank, stream);
}

template <int Parts>
inline void wide(const Storage* m, const float* norm, const uint8_t* x, float* y, Temp* buf, int rank, cudaStream_t st) {
    static_assert(Parts == 2 || Parts == 4);
    static_assert(Parts * (8ull * N * sizeof(float) + sizeof(Temp)) <= Parts * (16u << 20));
    constexpr int stride = 8 * Groups * sizeof(QBlock);
    for (int p = 0; p < Parts; ++p)
        prep<<<8, 256, 0, st>>>(reinterpret_cast<const QBlock*>(x + p * stride), norm, buf + p, 8);
    project_many<Parts><<<N / (Parts == 4 ? 32 : 16), 256, 0, st>>>(m, buf, y);
    for (int p = 0; p < Parts; ++p)
        finish(m, x + p * stride, y + 8 * p * N, buf + p, 8, rank, st);
}
}  // namespace basalt::kernels::smallhead

namespace basalt::kernels {
bool mx_head_layout(uint8_t* weights, const float* norm, void* scratch, size_t bytes, bool encode, bool dry, bool& supported,
                    void* stream) {
    namespace h = smallhead;
    supported = false;
    if (!weights || !norm || !scratch || bytes < 32u * 1024 * 1024 || (!encode && dry)) return false;
    h::PackCount out[h::Tiles]{};
    if (!h::layout(weights, norm, scratch, encode, dry, static_cast<cudaStream_t>(stream), out)) return false;
    for (auto v : out)
        if (v.invalid || v.used >= unsigned(h::words)) return dry;
    supported = true;
    return true;
}
void mx_head_take(const uint8_t* weights, const int32_t* ids, int n, uint8_t* out, void* stream) {
    smallhead::take<<<n * 12, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const smallhead::Storage*>(weights), ids, out);
}
void mx_head_bound(const float* norm, const uint8_t* weights, const void* xq, float* y, int rows, int rank, void* stream) {
    namespace h = smallhead;
    auto* scratch = reinterpret_cast<h::Temp*>(y + rows * h::N);
    if (rows == 16 || rows == 32) {
        auto* m = reinterpret_cast<const h::Storage*>(weights);
        auto* x = static_cast<const uint8_t*>(xq);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows == 16) return h::wide<2>(m, norm, x, y, scratch, rank, st);
        return h::wide<4>(m, norm, x, y, scratch, rank, st);
    }
    for (int i = 0; i < rows; i += 8)
        h::run<8>(reinterpret_cast<const h::Storage*>(weights), norm,
                  static_cast<const uint8_t*>(xq) + i * h::Groups * sizeof(h::QBlock), y + i * h::N, scratch,
                  rows - i < 8 ? rows - i : 8, rank, static_cast<cudaStream_t>(stream));
}
}  // namespace basalt::kernels
