// src/models/museglimmer/session_forward.cpp - a Muse Glimmer session's forward: a call's staging, the window's graph, the
// layers' body and the draw.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <stdexcept>

namespace basalt::models::museglimmer {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// The global layers' launch bound: a power of two at least the keys of the call's last position.
int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`); returns the global layers'
// launch bound.
int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    staged_h_ = io;
    return full_keys_of(last);
}

// The drafter can start a transfer before forward. Choose the layout
// before either path can use it. A move between layouts discards all
// device mirrors, including pending credits for the first layer.
void Session::select_prefix(int64_t pos) {
    if (!x_ || !x_->upper_start || x_ != sh_.get()) return;
    const bool ends = pos >= 0 && pos <= x_->upper_start - kRows;
    if (x_->using_ends == ends) return;
    x_->prefix.swap(x_->alternate);
    std::swap(x_->cache_cells, x_->alternate_cells);
    x_->using_ends = ends;
    keep_device_before(0);
}

// Only immutable, committed buckets are reused. The first copy runs before
// capture or replay, in the same stream as the fork of the transfer stream.
bool Session::cache_prefix(int64_t end, std::string& err) {
    const int64_t want = std::min(end, x_->cache_cells);
    // A rewind can move the DMA boundary back by more than the rewind
    // itself. Staging may overwrite any borrowed cell at or beyond want.
    prefix_valid_[1] = std::min(prefix_valid_[1], want);
    if (x_->prefix.empty() || want <= std::min(prefix_valid_[0], prefix_valid_[1])) return true;
    for (auto& a : x_->prefix) {
        const int64_t at = prefix_valid_[a.borrowed];
        if (want <= at) continue;
        const size_t offset = (size_t) at * cell_bytes();
        const size_t n = (size_t) (want - at) * cell_bytes();
        if (cudaMemcpyAsync(a.k + offset, static_cast<const uint8_t*>(a.src_k) + offset, n,
                            cudaMemcpyDefault, stream_) != cudaSuccess ||
            cudaMemcpyAsync(a.v + offset, static_cast<const uint8_t*>(a.src_v) + offset, n,
                            cudaMemcpyDefault, stream_) != cudaSuccess) {
            err = "the global KV prefix transfer failed";
            return false;
        }
    }
    for (auto& n : prefix_valid_) n = std::max(n, want);
    return true;
}

// Both planes of transfer slot zero are free after the last reader.
// The graph records that reader's event, while a draft records a fresh
// one after uploading its inputs. Join before returning either result.
bool Session::start_first(int64_t from, int64_t to, bool after_layers) {
    Shared& x = *x_;
    const auto& source = x.prefix.front();
    const size_t off = (size_t) from * cell_bytes(), bytes = (size_t) (to - from) * cell_bytes();
    auto copy = [&](void* dst, const void* src) {
        return cudaMemcpyAsync(static_cast<uint8_t*>(dst) + off, static_cast<const uint8_t*>(src) + off,
                               bytes, cudaMemcpyDefault, x.kv_copy) == cudaSuccess;
    };
    if (!after_layers && cudaEventRecord(x.kv_copy_ready[0], stream_) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(x.kv_copy, x.kv_copy_ready[0], 0) != cudaSuccess) return false;
    const bool ok = copy(x.prompt.stage_k(), source.src_k) && copy(x.prompt.stage_v(), source.src_v);
    if (cudaEventRecord(x.kv_copy_done[0], x.kv_copy) != cudaSuccess) {
        cudaStreamSynchronize(x.kv_copy);
        return false;
    }
    if (!ok) finish_first();
    return ok;
}

bool Session::finish_first() {
    if (cudaStreamWaitEvent(stream_, x_->kv_copy_done[0], 0) == cudaSuccess) return true;
    cudaStreamSynchronize(x_->kv_copy);
    return false;
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions,
                      bool tree) {
    const int64_t staged_keys = stage(tokens, rows, pos0, positions);
    // Global attention saturates the launch grid at 64 chunks by 1024 keys. All
    // solo buckets launch the same graph. The device still splits using each
    // row's actual position. Split-card dispatch keeps its original key.
    const int64_t keys = m_.cut().split() ? staged_keys : full_keys_of(m_.context() - 1);
    if (tree)
        cudaMemcpyAsync(x_->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    int64_t min_pos = pos0;
    if (positions)
        for (int i = 0; i < rows; ++i) min_pos = std::min<int64_t>(min_pos, positions[i]);
    select_prefix(!view_ && (!positions || tree) && min_pos == pos0 && rows <= kRows ? pos0 : -1);
    // A window entirely inside the device prefix needs no transfer slots.
    // The previous proposal may have been compacted to different cells.
    // Read the recent committed cells from the host with this window's new
    // rows, and use the ordinary prefix transfer only to fill a larger gap.
    const bool resident = x_->cache_cells > 0 && min_pos == pos0 && pos0 >= 0 &&
                          pos0 + rows <= x_->cache_cells && (!positions || tree) &&
                          !view_ && alone() && x_ == sh_.get() && !x_->prefix.empty();
    const int64_t dma_prefix = m_.kv_host_vmm() && !resident ? transfer_end(min_pos) : 0;
    uint64_t key = ((uint64_t) tree << 62) | ((uint64_t) (dma_prefix >> kSoloShift) << 40) |
                         ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) return split_window(rows, head, keys, logits_, key, err, dma_prefix) && check(err);
    if (m_.kv_host_vmm() && !view_ && m_.sessions() == 1) {
        keep_before(min_pos);
        const int64_t committed = resident ? std::max<int64_t>(0, min_pos - kRows) : dma_prefix;
        if (!cache_prefix(committed, err)) return false;
        // Captured copy lengths vary with the prefix. Retain only the current and
        // previous lengths. A long sequence of tool results used to keep up
        // to 64 different executable graphs of each verification shape.
        if (graph_prefix_ != dma_prefix) {
            last_graph_prefix_ = graph_prefix_;
            graph_prefix_ = dma_prefix;
            const auto stale = [&](uint64_t k) {
                const int64_t n = (int64_t) ((k >> 40) & 0xffffu) << kSoloShift;
                return n != graph_prefix_ && n != last_graph_prefix_;
            };
            std::erase_if(graphs_, [&](const auto& g) { return stale(g.first); });
            std::erase_if(direct_, stale);
        }
    }
    const bool early = can_stage(dma_prefix);
    const unsigned parts = early && dma_prefix == staged_bucket_ ? staged_parts_ : 0;
    staged_parts_ = 0;
    const int64_t staged = parts ? staged_until(dma_prefix, parts) : 0;
    const bool carry = early && head > 0 && dma_prefix > x_->cache_cells + kDraftSpan;
    // Captured memcpy addresses include the already staged length.
    key |= ((uint64_t) parts << 56) | ((uint64_t) resident << 58) | ((uint64_t) x_->using_ends << 59);
    const auto success = [&]() {
        if (!check(err)) return false;
        if (resident) prefix_valid_[0] = prefix_valid_[1] = min_pos;
        if (carry) {
            staged_bucket_ = dma_prefix;
            staged_parts_ = kDuringHead;
        }
        return true;
    };
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && success();
    const auto run = [&]() {
        if (body(rows, head, keys, logits_, tree, dma_prefix, staged, carry, resident)) return true;
        err = "the first global KV transfer failed";
        return false;
    };
    if (direct_.insert(key).second) return run() && success();
    core::CapturedGraph gr;
    if (!gr.begin(stream_, err)) return false;
    const bool ok = run();
    if (!gr.end(stream_, err) || !ok) return false;
    if (!gr.launch(stream_, err)) return false;
    graphs_.emplace(key, std::move(gr));
    return success();
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.gate = a.gate + (size_t) r0 * a.ld_gate;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.stq_suh) g.stq_r0 = a.stq_r0 + r0;
        if (a.tree) g.tree = a.tree + (size_t) r0 * kTreeSlots;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, st);
    }
}

// A Q6_K matrix's product: the bf16 rows as Q8_1 blocks (the pack's Q6_K dot is llama.cpp's: Q8_1 activations, an exact integer
// dot per block, fp32 sums), native_mmvq's Q6_K kernels over them (one summation order at every column count: a row's bits do
// not depend on the rows beside it), the rows moved to y's row stride when it is wider than the matrix's rows.
static void q6k_product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    if (!x.xq) throw std::runtime_error("museglimmer: a Q6_K product without its scratch");
    const int K = (int) m.K, N = (int) m.rows;
    bk::native_quantize_q8_1_bf16(static_cast<const uint16_t*>(act), x.xq, K, rows, st);
    float* out = ld_y == N ? y : x.yc;
    bk::native_mmvq(14, m.w, x.xq, out, K, N, rows, st);
    if (out != y) cudaMemcpy2DAsync(y, (size_t) ld_y * 4, out, (size_t) N * 4, (size_t) N * 4, (size_t) rows, cudaMemcpyDeviceToDevice, st);
}

void mat_product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    if (m.q6k()) return q6k_product(x, m, y, ld_y, rows, act, st);
    wg::Call c;
    c.fmt = m.fmt;
    c.q8_columns = m.q8_columns;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, act, rows, x.ws, st);
}

// An 8-bit pack's MLP over the bf16 rows in x.act into x.mlp: gate and up (the two halves of ffn_gate_up) in one launch on
// one Q8_1 input, their SwiGLU rounded to Q8_1, then down.
void Session::mx8_mlp(const Shared& x, const LayerWeights& w, int rows, cudaStream_t st) {
    const int E = g_.n_embd, F = g_.n_ff;
    float *gate = x.mx_gu, *up = x.mx_gu + (size_t) x.R * F;
    bk::to_f32(static_cast<const uint16_t*>(x.act), x.mx_in, (int64_t) rows * E, st);
    bk::native_quantize_q8_1(x.mx_in, x.mx_q, E, rows, st);
    bk::native_mxfp8_mmvq_pair(w.gate_up.w, w.gate_up.w + mx8_bytes(F, E), x.mx_q, gate, up, E, F, rows, st);
    bk::native_swiglu_quantize_q8_1(gate, up, x.mx_q, F, rows, st);
    bk::native_mxfp8_mmvq(w.down.w, x.mx_q, x.mlp, F, E, rows, st);
}

void Session::product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    if (m_.pack().mx8) {
        bk::to_f32(static_cast<const uint16_t*>(act), x.mx_in, (int64_t) rows * m.K, st);
        bk::native_quantize_q8_1(x.mx_in, x.mx_q, (int) m.K, rows, st);
        bk::native_mxfp8_mmvq(m.w, x.mx_q, y, (int) m.K, (int) m.rows, rows, st);
        return;
    }
    mat_product(x, m, y, ld_y, rows, act, st);
}

// The attention's q, gate, k and v rows into x.qg ([rows][QG]): one stacked matrix (the release's, or four of one type), or the
// four apart (a UD mix), each its own type's kernel; neighbouring Q8_0 ones run as one window call.
void Session::attn_products(const Shared& x, const LayerWeights& w, int rows, cudaStream_t st) {
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    if (!w.attn_split) return product(x, w.qgkv, x.qg, QG, rows, x.act, st);
    const Mat* ms[4] = {&w.aq, &w.ag, &w.ak, &w.av};
    const int64_t at[4] = {0, qd, 2 * qd, 2 * qd + kd};
    for (int i = 0; i < 4;) {
        int j = i;
        while (j < 4 && j - i < wg::kMaxMatrices && ms[j]->q8()) ++j;
        if (j == i) {   // a Q6_K one
            product(x, *ms[i], x.qg + at[i], QG, rows, x.act, st);
            ++i;
            continue;
        }
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.q8_columns = ms[i]->q8_columns;
        c.K = g_.n_embd;
        for (int k = i; k < j; ++k) c.m[k - i] = {ms[k]->w, ms[k]->rows, ms[k]->scale, x.qg + at[k], QG};
        c.n = j - i;
        wg::gemm(c, x.act, rows, x.ws, st);
        i = j;
    }
}

// The MLP's gate and up: one SwiGLU call when both are windows' (Q8_0 or NVFP4), else each its own product into fp32 rows and the
// SwiGLU rounded once to bf16 (the epilogue's formula), into x.act_h.
void Session::gate_up(const Shared& x, const LayerWeights& w, int rows, cudaStream_t st) {
    if (!w.gate.q6k() && !w.up.q6k()) {
        wg::Call c;
        c.fmt = w.gate.fmt;
        c.q8_columns = w.gate.q8_columns;
        c.K = g_.n_embd;
        c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, g_.n_ff};
        c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, g_.n_ff};
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
        c.act_out = x.act_h;
        wg::gemm(c, x.act, rows, x.ws, st);
        return;
    }
    product(x, w.gate, x.gf, g_.n_ff, rows, x.act, st);
    product(x, w.up, x.uf, g_.n_ff, rows, x.act, st);
    swiglu_bf16(x.gf, x.uf, (int64_t) rows * g_.n_ff, x.act_h, st);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn, the
// head over the last `head` rows into `logits` ([head][V], scaled and softcapped). Every product is the pack's weights (the
// release's NVFP4, or a Q8_0 pack's Q8) against bf16 activations (A16).
bool Session::body(int rows, int head, int64_t full_keys, float* logits, bool tree, int64_t dma_prefix,
                   int64_t staged, bool carry, bool resident) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int32_t* tok = x.io;
    bk::PdlScope pdl(true, true);
    embed_tokens(m_, tok, rows, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    layers(x, 0, g_.n_layers, rows, full_keys, stream_, tree, dma_prefix, staged, resident);
    if (head <= 0) return true;
    if (carry && !start_first(x.cache_cells, staged_until(dma_prefix, kDuringHead), true)) return false;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
    return !carry || finish_first();
}

// Both the transfer and the reader derive this span from the original
// host addresses. Never use the prefix for split, segmented, or window KV.
DevicePrefix first_cells(const Shared& x, const void* k, const void* v, int64_t limit) {
    if (limit > 0)
        for (const auto& a : x.prefix)
            if (a.src_k == k && a.src_v == v) return {a.k, a.v, std::min(limit, x.cache_cells)};
    return {};
}

// Stage `[0..prefix-1]` via DMA (Prefix), `[prefix..last]` via SM kernel (Tail), or `[0..last]` (Full) into `x.kv_k[buf]`.
void stage_global_kv(Shared& x, const MuseGlimmerModel& m, const LayerShape& s, KvType kv_type, KvSegs& kv, const int32_t* pos,
                     int rows, const int32_t* tree, const model::BatchView* view, int64_t full_keys, int64_t dma_prefix,
                     int buf, StageHostMode mode, bool update_kv, cudaStream_t st, int64_t staged = 0) {
    const int64_t cb = (int64_t) kv_cell_bytes(kv_type, s.n_kv, s.hd);
    void* base_k = x.kv_alias_prompt
        ? (x.prompt.stage_k() ? static_cast<uint8_t*>(x.prompt.stage_k()) + (buf ? x.kv_alias_stride : 0) : nullptr)
        : x.kv_k[buf];
    void* base_v = x.kv_alias_prompt
        ? (x.prompt.stage_v() ? static_cast<uint8_t*>(x.prompt.stage_v()) + (buf ? x.kv_alias_stride : 0) : nullptr)
        : x.kv_v[buf];
    if (cb <= 0 || !base_k || !base_v) return;
    const int64_t cap_cells = (int64_t) (x.kv_cap_bytes / (uint64_t) cb);
    if (cap_cells <= 0) return;
    const auto copy_one = [&](const void* k_src, const void* v_src, void* k_dst, void* v_dst, const int32_t* p_ptr,
                              int seg_rows, int64_t seg_cap, int64_t seg_prefix) {
        const int64_t p_cells = std::min(seg_prefix, seg_cap);
        if (mode == StageHostMode::Prefix) {
            if (p_cells > 0) {
                const size_t bytes = (size_t) p_cells * (size_t) cb;
                const DevicePrefix keep = !view && !kv.at.n ? first_cells(x, k_src, v_src, p_cells) : DevicePrefix{};
                const size_t resident = (size_t) std::max(keep.cells, std::min(p_cells, staged)) * cb;
                if (resident < bytes) {
                    cudaMemcpyAsync(static_cast<uint8_t*>(k_dst) + resident, static_cast<const uint8_t*>(k_src) + resident,
                                    bytes - resident, cudaMemcpyDefault, st);
                    cudaMemcpyAsync(static_cast<uint8_t*>(v_dst) + resident, static_cast<const uint8_t*>(v_src) + resident,
                                    bytes - resident, cudaMemcpyDefault, st);
                }
            }
            return;
        }
        StageHostKv sk;
        sk.k_src = k_src;
        sk.v_src = v_src;
        sk.k_dst = k_dst;
        sk.v_dst = v_dst;
        sk.cell_bytes = cb;
        sk.pos = p_ptr;
        sk.rows = seg_rows;
        sk.tree = tree;
        sk.max_cells = seg_cap;
        sk.mode = mode;
        sk.from_cell = mode == StageHostMode::Tail ? p_cells : -1;
        stage_host_kv(sk, st);
    };
    if (kv.at.n == 0) {
        copy_one(kv.c[0].k, kv.c[0].v, base_k, base_v, pos, rows, std::min(cap_cells, m.context()), dma_prefix);
        if (update_kv) {
            kv.c[0].k = base_k;
            kv.c[0].v = base_v;
        }
        return;
    }
    int64_t used = 0;
    for (int k = 0; k < kv.at.n; ++k) {
        const int seg_rows = kv.at.row0[k + 1] - kv.at.row0[k];
        const int64_t seg_cells = view
            ? host_stage_bucket(view->reqs[k].pos + view->reqs[k].n_tokens, m.context())
            : std::min<int64_t>(full_keys, m.context());
        if (used + seg_cells > cap_cells) continue;
        const int64_t seg_prefix = view ? host_dma_prefix(view->reqs[k].pos) : 0;
        uint8_t* k_dst = static_cast<uint8_t*>(base_k) + (size_t) used * (size_t) cb;
        uint8_t* v_dst = static_cast<uint8_t*>(base_v) + (size_t) used * (size_t) cb;
        copy_one(kv.c[k].k, kv.c[k].v, k_dst, v_dst, pos + kv.at.row0[k], seg_rows, seg_cells, seg_prefix);
        if (update_kv) {
            kv.c[k].k = k_dst;
            kv.c[k].v = v_dst;
        }
        used += seg_cells;
    }
}

// the keys a decode row's attention finds in L2 (attn_prep's warm_keys): every window layer's, the latest of a global
// layer's
constexpr int64_t kWarmKeys = 8192;

void Session::layers(Shared& x, int l0, int l1, int rows, int64_t full_keys, cudaStream_t st, bool tree, int64_t dma_prefix,
                     int64_t staged, bool resident) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    const int32_t* tree_pos = tree ? x.tree : nullptr;
    const bool async_stage = !resident && m_.kv_host_vmm() && x.kv_copy != nullptr && x.kv_stage_slots >= 2;
    const auto next_global = [&](int from) {
        for (int k = from; k < l1; ++k)
            if (!g_.swa[(size_t) k]) return k;
        return l1;
    };
    int g_idx = 0;
    if (async_stage) {
        const int first_g = next_global(l0);
        if (first_g < l1) {
            cudaEventRecord(x.kv_copy_ready[0], st);
            if (next_global(first_g + 1) < l1) cudaEventRecord(x.kv_copy_ready[1], st);
            cudaStreamWaitEvent(x.kv_copy, x.kv_copy_ready[0], 0);
            KvSegs gk = kv_segs(first_g);
            stage_global_kv(x, m_, m_.layer(first_g).sh, m_.layer_kv_type(first_g), gk, pos, rows, tree_pos, view_,
                            full_keys, dma_prefix, 0, StageHostMode::Prefix, false, x.kv_copy, staged);
            cudaEventRecord(x.kv_copy_done[0], x.kv_copy);
        }
    }
    for (int l = l0; l < l1; ++l) {   // a layer starts with its attention's input in x.act
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        if (w.stq_qgkv.blob) stq_dense_gemm(dense_of(w.stq_qgkv), x.act, true, x.qg, QG, rows, x.stq, st);
        else attn_products(x, w, rows, st);
        Prep p;
        p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.tree = tree_pos;
        p.warm_keys = (m_.kv_host_vmm() && s.window == 0) ? 0 : kWarmKeys;
        attn_prep(p, rows, st);
        DevicePrefix keep;
        int used_buf = -1;
        if (m_.kv_host_vmm() && s.window == 0) {
            if (resident) {
                // The table follows global layers in model order. attn_prep
                // and tree compaction still write the authoritative host KV.
                const auto& d = x.prefix[(size_t) g_idx++];
                StageHostKv copy;
                copy.k_src = d.src_k;
                copy.v_src = d.src_v;
                copy.k_dst = d.k;
                copy.v_dst = d.v;
                copy.cell_bytes = (int64_t) cell_bytes();
                copy.pos = pos;
                copy.rows = rows;
                copy.tree = tree_pos;
                copy.max_cells = x.cache_cells;
                copy.mode = StageHostMode::Refresh;
                copy.sm_blocks = 4;
                stage_host_kv(copy, st);
                p.kv.c[0].k = d.k;
                p.kv.c[0].v = d.v;
            } else if (async_stage) {
                if (!view_ && !p.kv.at.n)
                    keep = first_cells(x, p.kv.c[0].k, p.kv.c[0].v, dma_prefix);
                used_buf = g_idx & 1;
                cudaStreamWaitEvent(st, x.kv_copy_done[used_buf], 0);
                stage_global_kv(x, m_, s, p.kv_type, p.kv, pos, rows, tree_pos, view_, full_keys, dma_prefix, used_buf,
                                StageHostMode::Tail, true, st);
                const int ng = next_global(l + 1);
                if (ng < l1) {
                    const int nb = used_buf ^ 1;
                    cudaStreamWaitEvent(x.kv_copy, x.kv_copy_ready[nb], 0);
                    KvSegs nk = kv_segs(ng);
                    stage_global_kv(x, m_, m_.layer(ng).sh, m_.layer_kv_type(ng), nk, pos, rows, tree_pos, view_,
                                    full_keys, dma_prefix, nb, StageHostMode::Prefix, false, x.kv_copy);
                    cudaEventRecord(x.kv_copy_done[nb], x.kv_copy);
                }
                ++g_idx;
            } else {
                stage_global_kv(x, m_, s, p.kv_type, p.kv, pos, rows, tree_pos, view_, full_keys, dma_prefix, 0,
                                StageHostMode::Full, true, st);
            }
        }
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.prefix = keep;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        if (w.stq_o.blob) {
            a.stq_suh = w.stq_o.suh();
            a.stq_hi = x.stq.act_hi;
            a.stq_inv = x.stq.act_inv;
            a.stq_r0 = 0;
            a.stq_T = rows;
        }
        attn_rows(a, qd, rows, st);
        if (used_buf >= 0) cudaEventRecord(x.kv_copy_ready[used_buf], st);
        if (w.stq_o.blob) stq_dense_gemm_prepped(dense_of(w.stq_o), x.tmp, E, rows, x.stq, st);
        else product(x, w.o, x.tmp, E, rows, x.act, st);
        // the post-attention norm and residual, then the MLP's input
        add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, st);
        // the MLP: gate and up in one call, their SwiGLU out fused into down (or bf16 rows for NVFP4 down)
        if (m_.pack().mx8) {
            mx8_mlp(x, w, rows, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_dense_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x.act, true, x.mlp, E, rows,
                          x.stq, st);
        } else if (w.stq_gate.blob && w.stq_up.blob) {
            stq_dense_swiglu(dense_of(w.stq_gate), dense_of(w.stq_up), x.act, true, static_cast<uint16_t*>(x.act_h),
                             nullptr, rows, x.stq, st);
            product(x, w.down, x.mlp, E, rows, x.act_h, st);
        } else {
            gate_up(x, w, rows, st);
            if (w.stq_down.blob) stq_dense_gemm(dense_of(w.stq_down), x.act_h, true, x.mlp, E, rows, x.stq, st);
            else product(x, w.down, x.mlp, E, rows, x.act_h, st);
        }
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j) {
            if (kTapLayers[j] != l) continue;
            if (m_.card_of(l) == 0) drafter_tap(j, x.x, rows);
            else if (sh_->split->tap[(size_t) j]) bk::copy_from_mapped(sh_->split->tap[(size_t) j], x.x, (int64_t) rows * E, st);   // [split]
        }
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                             const int32_t* offsets) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) m_.verify_rows() * history_len_;
        if (d_hist_len_ < n) {
            // Reserve the whole service range once, only for requests with
            // penalties. A larger adapter request must not strand the last
            // buffer on growth or lose its address on allocation failure.
            const size_t capacity = std::max(n, (size_t) m_.verify_rows() * 4096);
            int32_t* next = nullptr;
            if (cudaMalloc((void**) &next, capacity * sizeof(int32_t)) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            if (d_hist_) cudaFree(d_hist_);
            d_hist_ = next;
            d_hist_len_ = capacity;
        }
        if (cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4,
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = "could not upload the sampling history";
            return nullptr;
        }
    }
    sampling_ = sp;
    sp.row_offsets = offsets;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::museglimmer
