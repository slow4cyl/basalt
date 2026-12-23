// src/models/museglimmer/session.cpp - a Muse Glimmer session's setup: the forward scratch its sessions share, the session's
// own buffers, and make_session.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/log.hpp"

namespace basalt::models::museglimmer {

Shared::~Shared() {
    if (kv_copy) cudaStreamSynchronize(kv_copy);
    for (int i = 0; i < 2; ++i) {
        if (kv_copy_ready[i]) cudaEventDestroy(kv_copy_ready[i]);
        if (kv_copy_done[i]) cudaEventDestroy(kv_copy_done[i]);
    }
    if (kv_copy) cudaStreamDestroy(kv_copy);
    if (draft_done) cudaEventDestroy(draft_done);
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. A split's later card runs no head.
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, int sessions, A&& a, bool head = true, bool drafter = false, bool has_stq = false,
                bool mx8 = false, size_t kv_stage_bytes = 0, int kv_stage_slots = 0) {
    const bool blog = head && sessions > 1;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, QG = 2 * qd + 2 * (int64_t) g.n_kv * g.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xn = f(R * E);
    s.qg = f(R * QG), s.qp = f(R * qd);
    s.act = a(wg::act_bytes(std::max<int64_t>(E, qd)));
    if (mx8) {
        s.mx_in = f(R * std::max<int64_t>(E, qd));
        s.mx_q = a(bk::native_q8_1_bytes((int) std::max<int64_t>({E, qd, (int64_t) g.n_ff}), (int) R));
        s.mx_gu = f(2 * R * g.n_ff);
    } else {
        s.act_h = a(wg::act_bytes(g.n_ff));
    }
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, g.hd));   // (attn_rows' groups)
    s.hraw = head ? f(R * head_stride(g)) : nullptr;
    if (g.q6k) {   // the Q6_K products' scratch (session_forward.cpp: mat_product, gate_up)
        const int64_t K = std::max<int64_t>({E, qd, (int64_t) g.n_ff}), rows = std::max<int64_t>({qd, (int64_t) g.n_kv * g.hd});
        s.xq = a((size_t) R * (size_t) (K / 32) * 36);
        s.yc = f(R * rows);
        s.gf = f(R * g.n_ff), s.uf = f(R * g.n_ff);
    }
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a(2 * R * 4);
    s.tree = (int32_t*) a((size_t) kRows * (kTreeSlots + 1) * 4);
    if (head && drafter && g.draft.layers > 0) lay_draft(s.draft, g, R, blog ? R : kRows, a);   // (the drafter runs on the main card)
    window_workspace(g, s.ws.partial_floats, s.ws.tickets_n, mx8);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;   // a call's groups each take their own part
    s.ws.partial_floats *= (size_t) groups;
    s.ws.tickets_n *= (size_t) groups;
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (has_stq) {
        const int64_t max_k = std::max<int64_t>(2 * std::max(E, qd), g.n_ff);
        const int64_t max_out = std::max<int64_t>(g.n_ff, QG);
        void* p = a(stq_decode_scratch_bytes((int) R, max_k, max_out));
        stq_decode_scratch_init(s.stq, p, (int) R, max_k, max_out);
    }
    if (kv_stage_bytes > 0 && kv_stage_slots > 0) {
        // Ping-pong alternates layers. Each plane must hold every segment of the batch.
        if (kv_stage_slots == 2 && sessions > 1) kv_stage_bytes *= (size_t) sessions;
        for (int i = 0; i < kv_stage_slots; ++i) {
            s.kv_k[i] = a(kv_stage_bytes);
            s.kv_v[i] = a(kv_stage_bytes);
        }
        s.kv_cap_bytes = kv_stage_bytes;
        s.kv_stage_slots = kv_stage_slots;
    }
}

// A session's own buffers beside the pool: the picks and the logprobs' rows; with a drafter, its drafts (its rings are in
// the session's fixed region of the pool).
template <class A>
void lay_own(int32_t*& pick, float*& lp, DraftState* ds, const Geometry& g, int rows, A&& a) {
    pick = (int32_t*) a(4 * kBatchRows);   // the leader can draw the whole batch
    lp = (float*) a((bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride) * 4);
    const DraftGeometry& d = g.draft;
    if (!ds || d.layers == 0) return;
    ds->cells = draft_ring_cells(d);
    ds->anchor = (int32_t*) a(4);
    ds->ids = (int32_t*) a(kRows * 4);
    ds->conf = (float*) a(kRows * 4);
    ds->tree = (bk::DraftTree*) a(sizeof(bk::DraftTree));
    ds->tree_scale = (float*) a(2 * kTreeNodes * 4);
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows, bool kv_host_vmm,
                      int kv_stage_slots) {
    const Geometry& g = pack.geo;
    const bool use_draft = drafter && g.draft.layers > 0;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    const int slots = kv_stage_slots >= 0 ? kv_stage_slots : (kv_host_vmm && sessions > 1 ? 1 : 0);
    const size_t kv_stage = (kv_host_vmm && slots > 0) ? (size_t) context * (size_t) kv_cell_bytes(kv, g.n_kv, g.hd) : 0;
    {
        Shared s;
        lay_shared(s, g, std::max(rows, window_rows(sessions)), sessions, count, true, use_draft, pack.has_stq, pack.mx8, kv_stage,
                   slots);
        if (sessions > 1)
            lay_shared(s, g, kRows, 1, count, true, use_draft, pack.has_stq, pack.mx8, 0, 0);   // the side scratch
    }
    const int64_t stage_cells = (kv_host_vmm || kv != KvType::F16) ? context : 0;
    const size_t min_stage_bytes = (kv_host_vmm && sessions == 1) ? host_vmm_alias_bytes(g, context, kv) : 0;
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, use_draft, pack.has_stq, stage_cells, pack.mx8, min_stage_bytes));
    int32_t* pick = nullptr;
    float* lp = nullptr;
    DraftState ds;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, use_draft ? &ds : nullptr, g, rows, count);
    return sum;
}

uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq, bool mx8, int64_t stage_cells,
                          size_t kv_stage_bytes, int kv_stage_slots) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Shared s;
    lay_shared(s, g, window_rows(sessions), sessions, count, false, false, has_stq, mx8, kv_stage_bytes, kv_stage_slots);
    return sum + core::cuda_malloc_bytes(PromptPath::bytes(g, drafter && g.draft.layers > 0, has_stq, stage_cells, mx8));
}

bool Shared::init(const MuseGlimmerModel& m, int rows, bool main, std::string& err, bool head) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    const int n_slots = (m.kv_host_vmm() && (main || !head)) ? m.kv_stage_slots() : 0;
    const bool alias = main && m.kv_alias_prompt();
    const int alloc_slots = alias ? 0 : n_slots;
    const size_t cell_b = (size_t) kv_cell_bytes(m.kv_type(), m.geo().n_kv, m.geo().hd);
    const size_t kv_stage = alloc_slots > 0 ? (size_t) m.context() * cell_b : 0;
    lay_shared(*this, m.geo(), R, main || !head ? m.sessions() : 1, a, head, m.has_drafter(), m.pack().has_stq, m.pack().mx8, kv_stage,
               alloc_slots);
    if (alias && m.kv_host_vmm()) {
        kv_alias_prompt = true;
        kv_alias_stride = (((size_t) m.context() * cell_b) + 255) & ~(size_t) 255;
        kv_stage_slots = n_slots;
        kv_cap_bytes = (size_t) m.context() * cell_b;
    }
    const bool ping_pong = m.kv_host_vmm() && (main || !head) && n_slots >= 2;
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (ok && m.has_drafter() && cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (ok && ping_pong) {
        if (cudaStreamCreateWithFlags(&kv_copy, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        for (int i = 0; i < 2 && ok; ++i)
            if (cudaEventCreateWithFlags(&kv_copy_ready[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_copy_done[i], cudaEventDisableTiming) != cudaSuccess)
                ok = false;
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    split_sync();
    graphs_.clear();
    split_graphs_.clear();
    if (d_hist_) cudaFree(d_hist_);
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // the caches come from the KV pool as the conversation grows: the global layers' cells side by side in one range of
    // the context, the window layers' rings side by side in one range of the ring; the logits are a fixed region, mapped
    // while the session holds a conversation. On a split each card's layers from its own pool.
    pooled_.clear();
    pooled_.resize((size_t) m_.cut().cards());
    uint8_t* fixed = (uint8_t*) pooled_[0].add_fixed(pool_fixed_bytes(g_, m_.has_drafter(), m_.verify_rows()), err);
    if (!fixed) return false;
    for (int card = 0; card < m_.cut().cards(); ++card) {
        const core::OnDevice on(m_.device_of(card));
        core::PooledKv& pooled = pooled_[(size_t) card];
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
        std::vector<uint64_t> full, ring;
        pool_cells(g_, m_.kv_type(), full, ring, ring_cap, m_.cut().begin(card), m_.cut().end(card));
        if (!full.empty()) {
            if (m_.kv_host_vmm()) {
                full_at.reserve(full.size());
                for (const uint64_t cb : full) {
                    void* p = pooled.add(cb, m_.context(), err, /*host_vmm=*/true);
                    if (!p) return false;
                    full_at.push_back(p);
                }
            } else if ((full_cs = pooled.add_cells(full, m_.context(), full_at, err, false)) == 0) {
                return false;
            }
        }
        if (!ring.empty() && (ring_cs = pooled.add_cells(ring, ring_cap, ring_at, err, false)) == 0) return false;
        size_t full_next = 0, ring_next = 0;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
            SegKv& c = caches_[(size_t) l];
            if (g_.swa[(size_t) l]) {
                c.cap = ring_cap;
                c.k = ring_at[ring_next++];
                c.v = ring_at[ring_next++];
                c.cs = c.vcs = ring_cs;
            } else {
                const int64_t cb = (int64_t) full[full_next];
                c.cap = m_.context();
                c.k = full_at[full_next++];
                c.v = full_at[full_next++];
                c.cs = c.vcs = full_cs ? full_cs : cb;
            }
        }
        pooled.set_unmapped(kSessionGraphs);   // what a running slot takes from the pool at least, its window graphs counted in it
    }
    logits_ = (float*) fixed;
    m_.set_least(pooled_[0].least_backing());
    if (m_.has_drafter()) ds_ = std::make_unique<DraftState>();
    lay_own(pick_, lp_, ds_.get(), g_, m_.verify_rows(), [&](size_t bytes) { return alloc(bytes, ok); });
    if (ds_ && ok) {
        float sc[2 * kTreeNodes];
        std::fill(sc, sc + 2 * kTreeNodes, 1.0f / kTreeTemp);
        if (cudaMemcpy(ds_->tree_scale, sc, sizeof sc, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (ds_ && ok) {   // the rings in the fixed region (new pages come cleared); the drafts' and the commits' pinned staging
        pool_draft_rings(g_, m_.verify_rows(), fixed, ds_->dk, ds_->dv);
        for (auto [p, n] : {std::pair<void**, size_t>{(void**) &ds_->ids_h, kRows * 4}, {(void**) &ds_->conf_h, kRows * 4},
                            {(void**) &ds_->tok_h, kRows * 4}, {(void**) &ds_->pos_h, kRows * 12}, {(void**) &ds_->cpos_h, kBatchRows * 12},
                            {(void**) &ds_->tree_h, sizeof(bk::DraftTree)}}) {
            if (ok && cudaMallocHost(p, n) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(*p);
        }
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * kBatchRows) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (ok && ds_ && cudaMallocHost((void**) &tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4) != cudaSuccess) ok = false;
    else if (ok && ds_) pinned_.push_back(tree_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    if (m_.prefix_cells() && m_.sessions() == 1 && x_->kv_alias_prompt && !m_.cut().split()) {
        size_t globals = 0;
        for (int l = 0; l < g_.n_layers; ++l) globals += !g_.swa[(size_t) l];
        const uint64_t row = 2 * globals * cell_bytes();
        const int64_t planned = m_.prefix_cells();
        constexpr int64_t step = 2048;
        const uint64_t budget = m_.prefix_room();
        // Reclaim at most the initial workspace allowance. Charge the
        // allocator's page rounding, including for the planned fallback.
        int64_t placed = row ? std::min<int64_t>(m_.context(), std::min<uint64_t>(budget / row,
            (uint64_t) planned + (256ull << 20) / row)) / step * step : 0;
        while (placed && core::cuda_malloc_bytes(placed * row) >= budget) placed -= step;
        uint8_t* p = nullptr;
        cudaError_t e = cudaSuccess;
        while (placed) {
            e = cudaMalloc((void**) &p, placed * row);
            if (e == cudaSuccess) {
                if (m_.prefix_room() > 0) break;
                e = cudaFree(p);
                p = nullptr;
                if (e != cudaSuccess) break;
            } else if (e == cudaErrorMemoryAllocation) {
                cudaGetLastError();
            } else {
                break;
            }
            // A competing allocation or fragmentation can exhaust the
            // optimistic fit. Fall back once, then use host KV alone.
            placed = placed > planned && core::cuda_malloc_bytes(planned * row) < m_.prefix_room() ? planned : 0;
        }
        if (e == cudaSuccess && p) {
            const size_t plane = (size_t) placed * cell_bytes();
            basalt::log::info("basalt museglimmer", "global KV prefix: %lld positions in %.1f MiB on device, host authoritative",
                              (long long) placed, (double) (placed * row) / (1 << 20));
            x_->bufs.push_back(p);
            // During solo decode, the two transfer slots receive only the part
            // beyond the common cached prefix. Their leading cells can hold
            // one layer each. The host remains authoritative. Both slots and
            // the rest of the prompt scratch are invalidated before a prompt.
            const size_t total = globals * 2;
            const size_t bytes = total * plane;
            const bool paired = x_->kv_copy && x_->kv_stage_slots == 2 && globals >= 3 &&
                                x_->prompt.stage_k() && x_->prompt.stage_v() &&
                                x_->kv_alias_stride >= (size_t) m_.context() * cell_bytes();
            auto* spare = x_->prompt.decode_space();
            // For the second layout put a plane at each end of the two K
            // and two V transfer slots. Never copy a window into that end.
            const auto layout = [&](bool ends, int64_t& cells, std::vector<Shared::Copy>& dst) {
                size_t owned = total, external = total;
                cells = ends ? 0 : placed;
                if (spare) {
                    const size_t need = total - (ends ? 8 : paired ? 4 : 0);
                    const int64_t limit = ends ? m_.context() / 2 : m_.context();
                    for (size_t count = 1; count <= need; ++count) {
                        const size_t cap = count == need ? bytes / count
                                          : std::min(bytes / count, x_->prompt.decode_bytes() / (need - count));
                        const int64_t rows = std::min<int64_t>(cap / cell_bytes(), limit) / 2048 * 2048;
                        if (rows > cells) {
                            owned = count;
                            external = need;
                            cells = rows;
                        }
                    }
                }
                if (ends) {
                    if (cells <= x_->cache_cells) return;
                    x_->upper_start = m_.context() - cells;
                }
                const size_t stride = (size_t) cells * cell_bytes();
                if (owned < total) {
                    if (ends)
                        basalt::log::info("basalt museglimmer", "extended decode prefix: %lld positions through %lld",
                                          (long long) cells, (long long) x_->upper_start);
                    else
                        basalt::log::info("basalt museglimmer", "decode prefix: %lld positions, %zu prompt and %zu transfer planes",
                                          (long long) cells, external - owned, total - external);
                }
                const auto address = [&](size_t i) -> uint8_t* {
                    if (i < owned) return p + i * stride;
                    if (i < external) return spare + (i - owned) * stride;
                    auto* base = static_cast<uint8_t*>(i % 2 ? x_->prompt.stage_v() : x_->prompt.stage_k());
                    const size_t pair = (i - external) / 2;
                    const size_t offset = pair >= 2 ? (size_t) x_->upper_start * cell_bytes() : 0;
                    return base + (pair % 2) * x_->kv_alias_stride + offset;
                };
                for (int l = 0; l < g_.n_layers; ++l) if (!g_.swa[(size_t) l]) {
                    const auto& c = caches_[(size_t) l];
                    const size_t i = 2 * dst.size();
                    dst.push_back({c.k, c.v, address(i), address(i + 1), i + 1 >= owned});
                }
            };
            layout(false, x_->cache_cells, x_->prefix);
            if (paired && spare && total > 8 && m_.context() / 2 > x_->cache_cells)
                layout(true, x_->alternate_cells, x_->alternate);
        } else {
            if (e != cudaSuccess && e != cudaErrorMemoryAllocation) {
                err = "could not initialize the global KV prefix";
                return false;
            }
            basalt::log::warn("basalt museglimmer", "the optional device prefix did not fit, using host cells");
        }
    }
    return !m_.cut().split() || split_init(err);
}

std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer
