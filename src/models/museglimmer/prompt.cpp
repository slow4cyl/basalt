// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;
namespace pq8 = basalt::prefill::q8;

Q8Prefill q8_prefill_mode() {
    static const Q8Prefill mode = [] {
        const char* e = std::getenv("BASALT_Q8_PREFILL");
        const std::string v = e ? e : "";
        if (v == "qgkv") return Q8Prefill::Qgkv;
        return v == "bf16" ? Q8Prefill::Bf16 : v == "both" ? Q8Prefill::Both : Q8Prefill::Int8;
    }();
    return mode;
}

bool use_q8_columns(const Geometry& g) {
    return g.q8 && !g.q6k &&
           g.n_embd % 128 == 0 && g.n_ff % 128 == 0 && g.hd % 128 == 0;
}

int64_t head_stride(const Geometry& g) {
    const int64_t rows = g.vocab_rows();
    return use_q8_columns(g) ? ((rows + 127) / 128) * 128 : rows;
}

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells,
                        bool mx8, size_t min_stage_bytes) {
    const size_t C = prompt_chunk(g), E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * C);
    // The two projection outputs are dead during attention. Size their storage
    // for one pair of expanded key and value planes (or 2-slot host-VMM `int8` alias), shared by every layer.
    const size_t min_floats = (min_stage_bytes + sizeof(float) - 1) / sizeof(float);
    const size_t raw = g.q8 && min_stage_bytes ? ((size_t) stage_cells * kv_cell_bytes(KvType::I8, g.n_kv, g.hd) + 255) & ~(size_t)255 : 0;
    // On Q8 the second slot is also the async prompt read. Keep it out of
    // reach of the first slot's projections, including on short contexts.
    // Pure Q8 with BF16 prompt GEMMs on a solo host cache. The private
    // upload goes at the end of each plane. Before it, tmp holds the
    // attention output plus one expanded matrix, and mlp holds the pair
    // of FFN products. Their use is ordered on the prompt stream.
    const bool bf_alias = raw && g.q8 && !g.q6k && !has_stq && q8_prefill_mode() == Q8Prefill::Bf16 &&
                          2 * g.draft.n_kv * g.draft.hd <= g.n_embd && F >= E && F >= 2 * qd + 2 * kd &&
                          (C * E * sizeof(float)) % 256 == 0;
    const bool high_q = g.q8 && !g.q6k && q8_prefill_mode() == Q8Prefill::Qgkv;
    const size_t q_weights = std::max((2 * qd + 2 * kd) * E, use_draft ? E * E : size_t{0});
    const size_t alias_work = bf_alias ? std::max(C * E + (F * E + 1) / 2, 2 * C * F)
                            : raw && high_q ? std::max(C * E + (q_weights + 1) / 2, C * F)
                            : C * E;
    const size_t plane = g.q8 ? std::max(alias_work + raw / sizeof(float), min_floats)
                              : std::max({C * E, ((size_t) stage_cells * kd + 1) / 2, min_floats});
    stage_bytes_ = plane * sizeof(float);
    // Keep the text-only, host-backed Q8 projection scratch contiguous
    // beyond the decode transfer buffers. All other layouts stay unchanged.
    const bool lend = raw && !g.q6k && !has_stq && q8_prefill_mode() != Q8Prefill::Both;
    if (!lend) x_ = c.take<float>(C * E);
    tmp_ = c.take<float>(plane), mlp_ = c.take<float>(plane);
    const size_t decode_at = (c.at + 255) & ~(size_t) 255;
    if (lend) x_ = c.take<float>(C * E);
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else if (!g.q8) {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    // the drafter's matrices (its fc blocks [E][E] the largest); a Q8_0 pack's v1 products: its gate and down (the int8 path needs none)
    wb_n_ = high_q ? q_weights : g.q8 && q8_prefill_mode() != Q8Prefill::Int8 ? F * E : use_draft ? E * E : 0;
    // a Q6_K matrix has no int8 path: every product of one is v1's, over the matrix written out as bf16 (the largest: n_ff x n_embd,
    // or the stacked attention's if one pack holds those as Q6_K)
    if (g.q6k) wb_n_ = std::max({wb_n_, F * E, (2 * qd + 2 * kd) * E, E * qd});
    // With W8A8 throughout, only draft taps and commits expand weights. They run
    // after both MLP outputs are consumed. One contiguous area also serves as
    // the temporary attention K/V planes, before the MLP on the same stream.
    const bool reuse = g.q8 && !g.q6k && (high_q || (use_draft && q8_prefill_mode() == Q8Prefill::Int8)) &&
                       wb_n_ <= 4 * C * F && (C * F * sizeof(float)) % 256 == 0;
    if (wb_n_ && !reuse && !bf_alias) wb_ = c.take<uint16_t>(wb_n_);
    one_ = nullptr;
    const auto blas_storage = [&] {
        if (wb_n_) {
            blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
            zero_ = c.take<float>(1);
            one_ = c.take<float>(1);
        }
    };
    if (!lend) blas_storage();
    if (g.q8) {   // the products' bf16 inputs, and the MLP's gate and up in fp32 (the SwiGLU rounds once, as the decode window's does)
        ab_ = c.take<uint16_t>(C * std::max(E, qd));
        hb_ = c.take<uint16_t>(C * F);
        // The transfer owns the last raw bytes in each plane until attention.
        // The output projection is consumed before the two MLP products.
        // SwiGLU consumes the products before down writes mlp_. A draft tap
        // runs last. Reserve the first C * E floats for the draft K and V.
        const size_t work = plane - raw / sizeof(float);
        if (bf_alias) {
            wb_ = tmp_ ? reinterpret_cast<uint16_t*>(tmp_ + C * E) : nullptr;
            gf_ = mlp_;
            uf_ = mlp_ ? mlp_ + C * F : nullptr;
        } else if (raw && reuse && work >= C * F && work >= C * E + (wb_n_ + 1) / 2 &&
            2 * g.draft.n_kv * g.draft.hd <= g.n_embd) {
            gf_ = tmp_;
            uf_ = mlp_;
            wb_ = tmp_ ? reinterpret_cast<uint16_t*>(tmp_ + C * E) : nullptr;
        } else {
            gf_ = c.take<float>(2 * C * F);
            uf_ = gf_ ? gf_ + C * F : nullptr;
            if (reuse) wb_ = reinterpret_cast<uint16_t*>(gf_);
        }
        if (q8_prefill_mode() != Q8Prefill::Bf16) {
            a8_ = c.take<uint8_t>(pq8::act_bytes((int64_t) C, (int64_t) std::max({E, qd, F})));
            if (!use_q8_columns(g)) {
                // Mixed formats retain row-major scales. Transpose the active pair into scratch.
                const size_t sct = std::max({pq8::scale_plane_bytes(2 * qd + 2 * kd, E), pq8::scale_plane_bytes(E, qd),
                                             pq8::scale_plane_bytes(F, E), pq8::scale_plane_bytes(E, F)});
                sct_[0] = c.take<uint8_t>(sct);
                sct_[1] = c.take<uint8_t>(sct);
            }
        }
    }
    if (use_draft) {
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
    decode_bytes_ = lend ? c.at - decode_at : 0;
    if (lend) blas_storage();
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8, size_t min_stage_bytes) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8, min_stage_bytes);
    return c.at;
}

void PromptPath::free_kv_prefetch() {
    if (kv_copy_) cudaStreamSynchronize(kv_copy_);
    if (kv_k_) {
        cudaFree(kv_k_);
        kv_k_ = nullptr;
    }
    if (kv_v_) {
        cudaFree(kv_v_);
        kv_v_ = nullptr;
    }
    kv_cap_ = 0;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    free_kv_prefetch();
    if (kv_ready_) cudaEventDestroy(kv_ready_);
    if (kv_done_) cudaEventDestroy(kv_done_);
    if (kv_copy_) cudaStreamDestroy(kv_copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (m.kv_host_vmm() && m.geo().q8 &&
        (cudaStreamCreateWithFlags(&kv_copy_, cudaStreamNonBlocking) != cudaSuccess ||
         cudaEventCreateWithFlags(&kv_ready_, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&kv_done_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "failed to create the Q8 KV copy stream";
        return false;
    }
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) prompt_chunk(m_->geo()) * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) prompt_chunk(m_->geo()) * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (use_draft || m.geo().q6k || (m.geo().q8 && q8_prefill_mode() != Q8Prefill::Int8)) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    q8_int8_ = q8_prefill_mode() != Q8Prefill::Bf16;
    return unpark(err);
}

void PromptPath::park() {
    if (!base_ && !kv_k_ && !kv_v_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    free_kv_prefetch();
    if (base_) {
        cudaFree(base_);
        base_ = nullptr;
    }
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    Carve c;
    const int64_t cells = (m_->kv_host_vmm() || (!m_->cut().split() && m_->kv_type() != KvType::F16)) ? m_->context() : 0;
    const size_t min_stage_bytes =
        (m_->kv_host_vmm() && !m_->cut().split() && m_->sessions() == 1)
            ? host_vmm_alias_bytes(m_->geo(), m_->context(), m_->kv_type())
            : 0;
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes);
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes);
    if (zero_) cudaMemset(zero_, 0, sizeof(float));
    if (one_) {
        const float one = 1.0f;
        cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice);
    }
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[prompt_chunk(m_->geo()) + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + prompt_chunk(m_->geo()), io_h_ + prompt_chunk(m_->geo()), (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + prompt_chunk(m_->geo());
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1, bool taps, bool kv_only, int draft_cut) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[prompt_chunk(m_->geo()) + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + prompt_chunk(m_->geo()), io_h_ + prompt_chunk(m_->geo()), (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    embed_tokens(m, io_, rows, x_, st);
    const int32_t* pos = io_ + prompt_chunk(m_->geo());
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced, taps, kv_only, draft_cut);
}

// The drafter's products and a Q8_0 pack's: the weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (an NVFP4 matrix's exact, its tensor scale applied
// to the sums; a Q8 matrix's the values its decode window multiplies by, no tensor scale).
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st, int cut) {
    if ((size_t) (w.rows * w.K) > wb_n_) throw std::runtime_error("museglimmer prompt: a matrix larger than the prompt path's bf16 weights");
    if (w.q8()) bk::wgemm::q8_to_bf16(w.w, w.rows, w.K, wb_, st, w.q8_columns);
    else if (w.q6k()) bk::dequant_bf16(14, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const float* alpha = w.q8() || w.q6k() ? one_ : w.scale;
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, alpha, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const auto project = [&](int offset, int count) {
        const auto* in = static_cast<const uint16_t*>(act) + offset * w.K;
        const auto e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, count, (int) w.K, alpha, wb, CUDA_R_16BF,
                                     (int) w.K, in, CUDA_R_16BF, (int) w.K, zero_, y + offset * ld, CUDA_R_32F, (int) ld,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
    };
    if (cut > 0 && cut < rows) {
        project(0, cut);
        project(cut, rows - cut);
    } else {
        project(0, rows);
    }
}

/// A Q8_0 matrix's fp16 block scales (the planes' [rows][K / 32] after the codes) transposed into `into` for the W8A8 GEMM.
const uint16_t* PromptPath::q8_scales_t(const Mat& w, void* into, cudaStream_t st) {
    const auto* sc = reinterpret_cast<const uint16_t*>(w.w + (uint64_t) w.rows * w.K);
    if (w.q8_columns) return sc;
    if (!into) throw std::logic_error("missing Q8 transpose workspace");
    pq8::transpose_scales(sc, w.rows, w.K, static_cast<uint16_t*>(into), st);
    return static_cast<const uint16_t*>(into);
}

// A Q8_0 pack's layers (forward's order and attention): the activations bf16 rows from the same packs the decode window's
// products read (norm_pack, pack), the MLP's gate and up in fp32 and their SwiGLU rounded once to the down product's bf16 rows.
// Every product is either W8A8 (the default: the bf16 rows quantized per 32 values to int8 planes, int8 tensor cores over the
// weights' own codes and block scales, fp32 sums) or v1 (cuBLAS over the weights' bf16 values, fp32 accumulation).
void PromptPath::forward_q8(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                            cudaStream_t st, bool paced, bool taps, bool kv_only, int draft_cut) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    const auto attn_input = [&](int l) { wg::norm_pack(x_, m.layer(l).attn_norm, g.rms_eps, E, rows, ab_, nullptr, st); };
    const bool i8 = q8_int8_ && a8_;
    // a product of the bf16 rows `act` (K values a row) into y [rows][ld]
    // (`quantized`: a8_ already holds `act`'s int8 planes, the caller's one quantize for several products of the same rows)
    const auto prod = [&](const Mat& w, float* y, int64_t ld, const uint16_t* act, bool quantized = false) {
        if (!i8 || !w.q8()) return product(w, y, ld, act, rows, st);   // (a Q6_K matrix: v1's)
        const uint16_t* sc = q8_scales_t(w, sct_[0], st);
        if (!quantized) pq8::quantize_h(act, true, rows, w.K, w.K, a8_, st);
        pq8::gemm(reinterpret_cast<const int8_t*>(w.w), sc, w.rows, w.K, a8_, rows, y, ld, pq8::Epilogue::Store, st,
                  w.q8_columns && !m.cut().split());
    };
    if (l0 == 0) attn_input(0);
    // Solo Q8. One raw prefix per global layer, transferred behind the
    // preceding layers' work. The fresh tail follows attn_prep on st.
    const bool host = m.kv_host_vmm();
    const size_t cb = host ? kv_cell_bytes(KvType::I8, g.n_kv, g.hd) : 0;
    const size_t stride = host ? (((size_t) m.context() * cb + 255) & ~(size_t)255) : 0;
    const size_t work = stage_bytes_ - stride;
    auto* const pk = reinterpret_cast<uint8_t*>(tmp_) + work;
    auto* const pv = reinterpret_cast<uint8_t*>(mlp_) + work;
    const size_t prefix = (size_t) pos0 * cb;
    const size_t tail = (size_t) rows * cb;
    const auto checked = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("Q8 KV prefetch: ") + cudaGetErrorString(e));
    };
    if (host && (!stride || stage_bytes_ < 2 * stride - 255 || prefix + tail > stride || !kv_copy_))
        throw std::runtime_error("Q8 KV transfer exceeds staging reservation");
    // A failure between enqueuing the first plane and recording both
    // completions still owns the source cells and both scratch buffers.
    // Wait before a retry can recycle them, without a successful-path sync.
    struct DrainOnThrow {
        cudaStream_t copy, main;
        int entered = std::uncaught_exceptions();
        ~DrainOnThrow() {
            if (copy && std::uncaught_exceptions() > entered) {
                cudaStreamSynchronize(copy);
                cudaStreamSynchronize(main);
            }
        }
    } drain{host ? kv_copy_ : nullptr, st};
    int pending = -1;
    const auto begin_next = [&](int from) {
        if (!host || !prefix) return;
        for (int j = from; j < l1; ++j) {
            if (m.layer(j).sh.window) continue;
            if (kv_only && j + 1 == g.n_layers && !(taps && tap_after(j))) return;
            const auto& v = caches[(size_t) j];
            if (v.cap < pos0 + rows || (size_t) v.cs != cb || (size_t) v.vcs != cb)
                throw std::runtime_error("Q8 global host KV layout mismatch");
            checked(cudaEventRecord(kv_ready_, st));
            checked(cudaStreamWaitEvent(kv_copy_, kv_ready_, 0));
            checked(cudaMemcpyAsync(pk, v.k, prefix, cudaMemcpyDefault, kv_copy_));
            checked(cudaMemcpyAsync(pv, v.v, prefix, cudaMemcpyDefault, kv_copy_));
            checked(cudaEventRecord(kv_done_, kv_copy_));
            pending = j;
            return;
        }
    };
    begin_next(l0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (!w.attn_split) {
            if (q8_prefill_mode() == Q8Prefill::Qgkv && !g.q6k) product(w.qgkv, qg_, QG, ab_, rows, st);
            else prod(w.qgkv, qg_, QG, ab_);
        } else {   // the four apart (a UD mix): each its own type's product, one int8 quantize of the rows for the Q8_0 ones
            const Mat* ms[4] = {&w.aq, &w.ag, &w.ak, &w.av};
            const int64_t at[4] = {0, qd, 2 * qd, 2 * qd + kd};
            bool quantized = false;
            for (int k = 0; k < 4; ++k) {
                if (i8 && ms[k]->q8() && !quantized) {
                    pq8::quantize_h(ab_, true, rows, E, E, a8_, st);
                    quantized = true;
                }
                prod(*ms[k], qg_ + at[k], QG, ab_, quantized);
            }
        }
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        if (kv_only && l + 1 == g.n_layers && !(taps && tap_after(l))) {
            if (paced) cudaEventRecord(pace_[(l / kSlice) % 2], st);
            break;
        }
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        const bool staged = host && !s.window;
        if (staged) {
            if (prefix) {
                if (pending != l) throw std::runtime_error("missing Q8 KV prefix");
                checked(cudaStreamWaitEvent(st, kv_done_, 0));
                pending = -1;
            }
            checked(cudaMemcpyAsync(pk + prefix, static_cast<const uint8_t*>(a.kv.k) + prefix, tail, cudaMemcpyDefault, st));
            checked(cudaMemcpyAsync(pv + prefix, static_cast<const uint8_t*>(a.kv.v) + prefix, tail, cudaMemcpyDefault, st));
            a.kv.k = pk;
            a.kv.v = pv;
            a.kv.cap = pos0 + rows;
            a.kv.cs = a.kv.vcs = (int64_t)cb;
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = work;
            // Both raw planes are private. begin_next waits for the entire
            // attention call before reusing either one on the copy stream.
            a.consume_raw = true;
        } else if (a.kv_type != KvType::F16 && !m.cut().split() && rows >= 128 && pos0 + rows >= 4096) {
            // Both MLP projections are overwritten after attention on this stream.
            a.stage_k = gf_;
            a.stage_v = uf_;
            a.stage_bytes = (size_t) prompt_chunk(g) * F * sizeof(float);
        }
        attn_prompt(a, rows, st);
        if (staged) begin_next(l + 1);
        if (i8 && w.o.q8() && pq8::pack_bf16(att_, nullptr, rows, qd, a8_, st)) {
            prod(w.o, tmp_, E, nullptr, true);
        } else {
            wg::pack(att_, qd, qd, rows, ab_, st);
            prod(w.o, tmp_, E, ab_);
        }
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        wg::norm_pack(x_, w.ffn_norm, g.rms_eps, E, rows, ab_, nullptr, st);
        bool packed = false;
        if (i8 && w.gate.q8() && w.up.q8()) {   // gate and up share their input rows: quantized once, one launch
            pq8::quantize_h(ab_, true, rows, E, E, a8_, st);
            const pq8::Segment seg[2] = {{reinterpret_cast<const int8_t*>(w.gate.w), w.gate.rows, q8_scales_t(w.gate, sct_[0], st), gf_, F},
                                         {reinterpret_cast<const int8_t*>(w.up.w), w.up.rows, q8_scales_t(w.up, sct_[1], st), uf_, F}};
            // The BF16 scratch is free until down. A dense Q8 row, including
            // padded block scales, fits there without touching the input a8_.
            if (!m.cut().split() && w.gate.q8_columns && w.up.q8_columns && w.down.q8_columns &&
                pq8::act_bytes(rows, F) <= (size_t) prompt_chunk(g) * F * sizeof(uint16_t))
                packed = pq8::pack_swiglu(seg[0], seg[1], E, a8_, rows, hb_, st);
            if (!packed) pq8::gemm_segmented(seg, 2, E, a8_, rows, pq8::Epilogue::Store, st);
        } else {
            prod(w.gate, gf_, F, ab_);
            prod(w.up, uf_, F, ab_);
        }
        if (packed) {
            const auto* sc = q8_scales_t(w.down, sct_[0], st);
            pq8::gemm(reinterpret_cast<const int8_t*>(w.down.w), sc, w.down.rows, F, hb_, rows, mlp_, E,
                      pq8::Epilogue::Store, st, true);
        } else if (i8 && w.down.q8() && pq8::pack_bf16(gf_, uf_, rows, F, a8_, st)) {
            prod(w.down, mlp_, E, nullptr, true);
        } else {
            swiglu_bf16(gf_, uf_, (int64_t) rows * F, hb_, st);
            prod(w.down, mlp_, E, hb_);
        }
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (taps && kTapLayers[j] == l) drafter_tap(j, x_, rows, st, draft_cut);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced, bool taps, bool kv_only, int draft_cut) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    if (g.q8) return forward_q8(l0, l1, rows, pos0, pos, caches, st, paced, taps, kv_only, draft_cut);
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (mx8 || m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    // Async DMA prefetch of `[0 .. pos0)` raw host-VMM global KV behind intervening layers/GEMMs.
    const bool use_kv_prefetch = m.kv_host_vmm() && pos0 > 0 && !m.cut().split();
    const uint64_t kv_keep = std::max<uint64_t>(256ull << 20, m.card_spare());
    const auto ensure_kv_buf = [&](size_t need_bytes) -> bool {
        if (!use_kv_prefetch || need_bytes == 0) return false;
        if (need_bytes <= kv_cap_) return kv_k_ && kv_v_ && kv_copy_ && kv_ready_ && kv_done_;
        if (kv_k_ || kv_v_) {
            cudaStreamSynchronize(st);
            free_kv_prefetch();
        }
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b <= kv_keep ||
            need_bytes * 2 > free_b - kv_keep)
            return false;
        if (!kv_copy_) {
            if (cudaStreamCreateWithFlags(&kv_copy_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_ready_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_done_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        const size_t alloc_b = std::min((size_t) (free_b - kv_keep) / 2, need_bytes + need_bytes / 4);
        if (cudaMalloc((void**) &kv_k_, alloc_b) != cudaSuccess || cudaMalloc((void**) &kv_v_, alloc_b) != cudaSuccess) {
            cudaGetLastError();
            free_kv_prefetch();
            return false;
        }
        kv_cap_ = alloc_b;
        return true;
    };
    const auto next_global = [&](int from) {
        for (int k = from; k < l1; ++k)
            if (m.layer(k).sh.window == 0) return k;
        return l1;
    };
    int prefetched_l = -1;
    const auto start_prefetch = [&](int gl) {
        if (!use_kv_prefetch || gl >= l1) return;
        const LayerShape& gs = m.layer(gl).sh;
        const int64_t cb = (int64_t) kv_cell_bytes(m.layer_kv_type(gl), gs.n_kv, gs.hd);
        const SegKv& gk = caches[(size_t) gl];
        if (cb <= 0 || gk.cap < pos0 + rows || (gk.cs && gk.cs != cb) || (gk.vcs && gk.vcs != cb)) return;
        const size_t need_bytes = (size_t) (pos0 + rows) * (size_t) cb;
        if (!ensure_kv_buf(need_bytes)) return;
        const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
        if (cudaEventRecord(kv_ready_, st) == cudaSuccess &&
            cudaStreamWaitEvent(kv_copy_, kv_ready_, 0) == cudaSuccess &&
            cudaMemcpyAsync(kv_k_, gk.k, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaMemcpyAsync(kv_v_, gk.v, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaEventRecord(kv_done_, kv_copy_) == cudaSuccess) {
            prefetched_l = gl;
        } else {
            cudaGetLastError();
        }
    };
    if (use_kv_prefetch) start_prefetch(next_global(l0));
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(w.qgkv, mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        if (kv_only && l + 1 == g.n_layers && !(taps && tap_after(l))) {
            if (paced) cudaEventRecord(pace_[(l / kSlice) % 2], st);
            break;
        }
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        const bool stage_host = m.kv_host_vmm() && s.window == 0;
        const bool used_prefetch = stage_host && prefetched_l == l;
        if (used_prefetch) {
            const int64_t cb = (int64_t) kv_cell_bytes(a.kv_type, s.n_kv, s.hd);
            const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
            const size_t tail_bytes = (size_t) rows * (size_t) cb;
            cudaStreamWaitEvent(st, kv_done_, 0);
            cudaMemcpyAsync(kv_k_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.k) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            cudaMemcpyAsync(kv_v_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.v) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            a.kv.k = kv_k_;
            a.kv.v = kv_v_;
            a.kv.cap = pos0 + rows;
            a.kv.cs = a.kv.vcs = cb;
            prefetched_l = -1;
        }
        const bool need_stage = (stage_host && !used_prefetch) ||
                                (a.kv_type != KvType::F16 && !m.cut().split() && rows >= 128 && pos0 + rows >= 4096);
        a.host_vmm = stage_host && !used_prefetch;
        if (need_stage) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
        }
        attn_prompt(a, rows, st);
        if (used_prefetch) start_prefetch(next_global(l + 1));
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product p = one(w.o, mxa_);
            p.dst = tmp_, p.ld_dst = E;
            mx::run(p, st);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product gu = one(w.gate_up, mxa_);
            gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
            mx::run(gu, st);
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            mx::Product dn = one(w.down, mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = (l + 1 < g.n_layers) && (mx8 || m.layer(l + 1).stq_qgkv.blob != nullptr);
        if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (taps && kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
