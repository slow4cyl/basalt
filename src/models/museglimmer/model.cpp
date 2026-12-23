// src/models/museglimmer/model.cpp - loads a Muse Glimmer pack: every weight to the main card as the release stores it, the
// norms' BF16 weights made fp32 factors, the context sized from what the weights leave, the sessions' caches from the KV
// pool.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/prompt.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;
constexpr int kTypeQ8_0 = 8;   // ggml's block_q8_0: 34 bytes per 32 values (an fp16 scale, 32 int8 codes)
constexpr int kTypeQ6_K = 14;  // ggml's block_q6_K: 210 bytes per 256 values (128 low and 64 high bit bytes, 16 int8 scales, an fp16 scale)

// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8 or nvfp4)
KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : kv == "int8" ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// A cell of a window layer (`window`) or a global one under --kv `kv`
uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) { return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd); }

// One conversation's device caches and fixed region at `context` positions.
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, bool kv_host_vmm = false) {
    uint64_t n = pool_fixed_bytes(g, drafter, rows);
    for (int l = 0; l < g.n_layers; ++l) {
        if (kv_host_vmm && !g.swa[(size_t) l]) continue;
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    return n;
}

uint64_t conv_host_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) n += 2 * cell_bytes(g, kv, false) * (uint64_t) context;
    return n;
}

// For long solo text sessions, the prompt cache can use more device
// space than the selector needs for its small lists of active rows.
bool map_selector(const Geometry& g, const model::LoadRequest& req, int64_t ctx, KvType kv) {
    if (!req.kv_host_vmm || !req.draft || req.vision || req.sessions != 1 || ctx < 131072 ||
        kv != KvType::I8 || !g.q8 || g.q6k || !g.draft.layers) return false;
    const auto& d = g.draft;
    const int64_t gather = (1 + (2LL * d.block - 3) * d.top_k) * d.rank;
    if (gather > 2LL * d.block * g.n_embd) return false;
    bool known = false;
    const uint64_t free = platform::ram_budget(&known, true);
    return known && free >= conv_host_bytes(g, ctx, kv) + 4ull * g.n_vocab * d.rank;
}

constexpr uint64_t kPrefixSlack = 128 * kMiB + kSessionGraphs;

// Only use memory beyond the requested context, pool, reserve, and graph
// allowance. One read-only duplicate for each plane, in 16 Ki-position buckets.
int64_t cached_positions(const Geometry& g, KvType type, int64_t ctx, uint64_t free_b, uint64_t charged) {
    if (!g.q8 || g.q6k || type != KvType::I8 || ctx <= 16384) return 0;
    constexpr int64_t step = 16384;
    constexpr uint64_t slack = kPrefixSlack;
    if (charged > free_b || free_b - charged <= slack) return 0;
    for (int64_t n = 6 * step; n >= step; n -= step)
        if (n < ctx && core::cuda_malloc_bytes(conv_host_bytes(g, n, type)) <= free_b - charged - slack) return n;
    return 0;
}

// The optional second buffer must leave room for the rest of the requested KV pool.
bool staging_fits(uint64_t need, uint64_t free_b, const core::KvFloorPlan& plan, int64_t floor) {
    if (need > free_b) return false;
    if (floor == 0) return true;
    const uint64_t bytes = plan.bytes(floor), held = plan.conv(plan.context);
    return bytes <= held || bytes - held <= free_b - need;
}

}  // namespace

void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int l0, int l1) {
    full.clear();
    ring.clear();
    ring_cap = ring_cells(g);
    for (int l = l0; l < (l1 < 0 ? g.n_layers : l1); ++l) {
        std::vector<uint64_t>& to = g.swa[(size_t) l] ? ring : full;
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
    }
}

namespace {
uint64_t logits_bytes(const Geometry& g, int rows) { return (uint64_t) rows * g.n_vocab * 4 + 1024; }
uint64_t ring_stride(const DraftGeometry& d) { return ((uint64_t) draft_ring_cells(d) * d.n_kv * d.hd * 2 + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows) {
    return logits_bytes(g, rows) + (drafter && g.draft.layers > 0 ? 2 * (uint64_t) g.draft.layers * ring_stride(g.draft) : 0);
}

void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv) {
    const uint64_t st = ring_stride(g.draft);
    uint8_t* p = at + logits_bytes(g, rows);
    dk.assign((size_t) g.draft.layers, nullptr);
    dv.assign((size_t) g.draft.layers, nullptr);
    for (int l = 0; l < g.draft.layers; ++l) {
        dk[(size_t) l] = (uint16_t*) (p + 2 * (uint64_t) l * st);
        dv[(size_t) l] = (uint16_t*) (p + (2 * (uint64_t) l + 1) * st);
    }
}

core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, int rows, uint64_t gran, int l0, int l1,
                                  bool main, bool kv_host_vmm) {
    const Geometry& g = pack.geo;
    std::vector<uint64_t> full, ring;
    int64_t ring_cap = 0;
    pool_cells(g, kv, full, ring, ring_cap, l0, l1);
    const auto stride = [](const std::vector<uint64_t>& v) {   // add_cells: each cache at a 16-byte offset
        uint64_t n = 0;
        for (const uint64_t c : v) n += (c + 15) & ~(uint64_t) 15;
        return n;
    };
    const uint64_t fixed = main ? pool_fixed_bytes(g, drafter, rows) : 0, full_b = kv_host_vmm ? 0 : stride(full),
                   ring_b = stride(ring);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * full_b, gran) +
               core::kv_pages((uint64_t) std::min(p, ring_cap) * ring_b, gran);
    };
    return s;
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const wg::Format tf = g.q8 ? wg::Format::Q8 : wg::Format::Nvfp4;   // the text matrices' format
    wg::Call c[5];
    for (wg::Call& x : c) x.fmt = tf;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    c[4].K = E, c[4].m[0].rows = head_stride(g);                                // the head
    if (g.q8) {   // a ggml pack's attention may be apart (the UD mix, session_forward.cpp): the Q8_0 ones of a layer in one call
        const int64_t F = g.n_ff;   // (a gate or up of one type apart from the other's, run alone: one matrix of F rows)
        const int64_t sets[][3] = {{qd, 0, 0}, {kd, 0, 0}, {qd, qd, 0}, {qd, kd, 0}, {kd, kd, 0}, {qd, qd, kd}, {qd, kd, kd}, {F, 0, 0}};
        for (const auto& set : sets) {
            wg::Call a;
            a.fmt = wg::Format::Q8;
            a.K = E;
            for (int i = 0; i < 3 && set[i] > 0; ++i) a.m[i].rows = set[i], a.n = i + 1;
            size_t p = 0, t = 0;
            wg::workspace_need(a, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    }
    size_t p = 0, t = 0;
    if (!mx8) {   // an 8-bit pack's text products are not window_gemm's
        for (const wg::Call& x : c) {
            wg::workspace_need(x, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    }
    const DraftGeometry& d = g.draft;
    if (d.layers == 0) return;
    // the drafter's products (drafter.cpp): a tap's block of fc, q k v, o, gate and up, down, k v of the context, the
    // convolutions' kernel projections and the selector's (BF16)
    const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    wg::Call dc[7];
    for (wg::Call& x : dc) x.fmt = wg::Format::Nvfp4;
    dc[0].K = E, dc[0].m[0].rows = E;
    dc[1].K = E, dc[1].m[0].rows = dq, dc[1].m[1].rows = dc[1].m[2].rows = dk, dc[1].n = 3;
    dc[2].K = dq, dc[2].m[0].rows = E;
    dc[3].K = E, dc[3].m[0].rows = dc[3].m[1].rows = d.n_ff, dc[3].n = 2, dc[3].epi = wg::Epilogue::SwiGLU;
    dc[4].K = d.n_ff, dc[4].m[0].rows = E;
    dc[5].fmt = wg::Format::Bf16, dc[5].K = E, dc[5].m[0].rows = 4 * E / d.conv_group;
    dc[6].fmt = wg::Format::Bf16, dc[6].K = E, dc[6].m[0].rows = d.rank;
    for (const wg::Call& x : dc) {
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

MuseGlimmerModel::MuseGlimmerModel() = default;

MuseGlimmerModel::~MuseGlimmerModel() {
    for (cudaStream_t s : clear_streams_)
        if (s) cudaStreamDestroy(s);
    for (const auto& [d, p] : dev_) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    if (embd_host_) cudaFreeHost(embd_host_);
    for (void* table : selector_host_) if (table) cudaFreeHost(table);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* MuseGlimmerModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(load_dev_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({load_dev_, p});
    return p;
}

// A norm's BF16 weights as the fp32 factors the kernels read: 1 + w for a layer's centered norms, w for the final one.
float* MuseGlimmerModel::norm(const std::string& name, bool centered, std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) E * 2) {
        err = name + (t ? " is not BF16 [n_embd]" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) E);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) E);
    for (int64_t i = 0; i < E; ++i) {
        uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        float w;
        std::memcpy(&w, &u, 4);
        f[(size_t) i] = centered ? 1.0f + w : w;
    }
    float* p = (float*) device_buf((uint64_t) E * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

float* MuseGlimmerModel::small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != 4) {
        err = name + (t ? " is not one F32" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    return static_cast<float*>(p);
}

float* MuseGlimmerModel::small_f32_opt(const std::string& name, core::LoadPlan& reads, int file, std::string& err) {
    if (!pack_.find(name)) return nullptr;
    return small_f32(name, reads, file, err);
}

// The bytes a ggml matrix [rows][K] takes in the pack (0: the type is not one this engine runs, or K is not whole blocks).
static uint64_t ggml_bytes(int type, int64_t rows, int64_t K) {
    if (type == kTypeQ8_0) return K % 32 == 0 ? (uint64_t) (rows * (K / 32) * 34) : 0;
    if (type == kTypeQ6_K) return K % 256 == 0 ? (uint64_t) (rows * (K / 256) * 210) : 0;
    return 0;
}

// Keep file reads aligned without paying cudaMalloc rounding for each projection.
static uint64_t plane_span(uint64_t n) {
    return (n + 4095) & ~uint64_t{4095};
}

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    const bool shaped = t && t->shape.size() == 2 && (int64_t) t->shape[0] == K && (int64_t) t->shape[1] == rows;
    // the tensor's own type picks the matrix's format: NVFP4 planes (the release's), or ggml blocks (a ggml pack's: Q8_0, or
    // Q6_K in the UD mix)
    const bool ggml = t && (t->type == kTypeQ8_0 || t->type == kTypeQ6_K);
    if (!shaped || !(ggml ? ggml_bytes(t->type, rows, K) != 0 && t->bytes == ggml_bytes(t->type, rows, K)
                          : t->type == kTypeNvfp4Planes && t->bytes == (uint64_t) nvfp4p::bytes(rows, K) && nvfp4p::fits(rows, K))) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES, Q8_0 or Q6_K [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    // A complete scale tile allows both head callers to use column scales.
    // Validate and load only the real rows, then append all-zero Q8 blocks.
    const int64_t physical = &m == &head_ && t->type == kTypeQ8_0 ? head_stride(pack_.geo) : rows;
    const uint64_t bytes = physical == rows ? t->bytes : ggml_bytes(kTypeQ8_0, physical, K);
    void* p = nullptr;
    const uint64_t size = plane_span(bytes);
    if (q8_next_ && load_dev_ == device_ && t->type == kTypeQ8_0 && size >= bytes && size <= q8_left_) {
        p = q8_next_;
        q8_next_ += size;
        q8_left_ -= size;
    } else {
        p = device_buf(bytes);
    }
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.rows = physical;
    m.K = K;
    weight_bytes_ += bytes;
    if (ggml) {
        m.scale = nullptr;   // no tensor scale
        if (t->type == kTypeQ6_K) {   // stays in ggml's blocks: native_mmvq reads them, dequant_bf16 writes them as bf16 for the prompt
            m.fmt = kernels::wgemm::Format::Q6K;
            return true;
        }
        m.fmt = kernels::wgemm::Format::Q8;   // laid out as planes once the reads have landed (q8_to_planes); the scales are in them
        q8_todo_.push_back({&m, load_dev_});
        return true;
    }
    m.fmt = kernels::wgemm::Format::Nvfp4;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

// An 8-bit pack's matrix: its MXFP8 blocks as stored, one read; no tensor scale.
bool MuseGlimmerModel::mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                               std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.scale = nullptr;
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    return true;
}

bool MuseGlimmerModel::proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n)) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        void* p = device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = load_dev_;
        reads.add(it);
        stq.blob = static_cast<const uint8_t*>(p);
        stq.rows = rows;
        stq.K = K;
        stq.rate_n = rate_n;
        stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    return mat(name, rows, K, reads, file, nv, err);
}

// The four attention tensors of one ggml type (rows[i] x K each) read one after another into one buffer: the ggml blocks of a
// stacked [sum rows][K] matrix are exactly their rows one after another, so the stacked Q8 planes (q8_to_planes) or Q6_K blocks
// are those of a pack that stores the stack.
bool MuseGlimmerModel::mat_stacked(const std::string (&names)[4], const int64_t (&rows)[4], int64_t K, core::LoadPlan& reads, int file,
                                   Mat& m, std::string& err) {
    const TensorRef* t[4];
    uint64_t total = 0;
    int64_t all = 0;
    for (int i = 0; i < 4; ++i) {
        t[i] = pack_.find(names[i] + ".weight");
        const bool shaped = t[i] && t[i]->shape.size() == 2 && (int64_t) t[i]->shape[0] == K && (int64_t) t[i]->shape[1] == rows[i];
        if (!shaped || t[i]->type != t[0]->type || ggml_bytes(t[i]->type, rows[i], K) == 0 || t[i]->bytes != ggml_bytes(t[i]->type, rows[i], K)) {
            err = names[i] + ".weight" + (t[i] ? " is not a Q8_0 or Q6_K [" + std::to_string(rows[i]) + "][" + std::to_string(K) + "] of the type of the stack's first" : " is missing");
            return false;
        }
        total += t[i]->bytes;
        all += rows[i];
    }
    void* p = device_buf(total);
    if (!p) {
        err = "out of device memory loading " + names[0];
        return false;
    }
    uint64_t at = 0;
    for (int i = 0; i < 4; ++i) {
        core::LoadItem it;
        it.file = file;
        it.off = t[i]->offset;
        it.bytes = t[i]->bytes;
        it.dev = static_cast<uint8_t*>(p) + at;
        it.device = load_dev_;
        reads.add(it);
        at += t[i]->bytes;
    }
    m.w = static_cast<uint8_t*>(p);
    m.rows = all;
    m.K = K;
    m.scale = nullptr;
    weight_bytes_ += total;
    if (t[0]->type == kTypeQ6_K) {
        m.fmt = kernels::wgemm::Format::Q6K;
    } else {
        m.fmt = kernels::wgemm::Format::Q8;
        q8_todo_.push_back({&m, load_dev_});
    }
    return true;
}

// The Q8_0 matrices as the file holds them (ggml's 34-byte blocks) to Q8 planes (the window products' format): each through a
// scratch of its size on its own card, copied back over the blocks it was made from.
bool MuseGlimmerModel::q8_to_planes(std::string& err) {
    std::map<int, uint64_t> need;   // each card's largest matrix: one scratch of it a card, freed after the last
    for (const auto& [m, dev] : q8_todo_) need[dev] = std::max(need[dev], (uint64_t) (m->rows * (m->K / 32) * 34));
    std::map<int, void*> scratch;
    const auto release = [&] {
        for (auto& [dev, p] : scratch) {
            const core::OnDevice on(dev);
            cudaFree(p);
        }
    };
    for (const auto& [dev, bytes] : need) {
        const core::OnDevice on(dev);
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            release();
            err = "out of device memory laying out the Q8_0 matrices as planes (" + std::to_string(bytes >> 20) + " MiB of scratch on CUDA" +
                  std::to_string(dev) + ")";
            return false;
        }
        scratch[dev] = p;
    }
    for (const auto& [m, dev] : q8_todo_) {
        const core::OnDevice on(dev);
        const uint64_t bytes = (uint64_t) (m->rows * (m->K / 32) * 34);
        if (m == &head_ && m->rows > pack_.geo.n_vocab) {
            const uint64_t used = ggml_bytes(kTypeQ8_0, pack_.geo.n_vocab, m->K);
            if (cudaMemset(const_cast<uint8_t*>(m->w) + used, 0, bytes - used) != cudaSuccess) {
                release();
                err = "could not clear padding in the Q8 output projection";
                return false;
            }
        }
        // Leave the table on its embedding path. Both the draft and the target head
        // share the text projections' window kernel for complete scale planes.
        m->q8_columns = m != &embd_ && use_q8_columns(pack_.geo) && m->rows % 128 == 0;
        if (m == &head_)
            basalt::log::info("basalt museglimmer", "Q8 head has %d tokens and %lld rows with %s scales",
                              pack_.geo.n_vocab, (long long) m->rows, m->q8_columns ? "column" : "row");
        if (m->q8_columns) {
            int8_t* codes = static_cast<int8_t*>(scratch[dev]);
            uint16_t* scales = reinterpret_cast<uint16_t*>(codes + m->rows * m->K);
            basalt::prefill::q8::from_q8_0(m->w, 0, m->rows, m->K, codes, scales, nullptr);
        } else {
            kernels::wgemm::q8_planes(m->w, m->rows, m->K, scratch[dev], nullptr);
        }
        const cudaError_t e = cudaMemcpy(const_cast<uint8_t*>(m->w), scratch[dev], bytes, cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) {
            cudaGetLastError();
            release();
            err = std::string("cannot lay out a Q8_0 matrix as planes: ") + cudaGetErrorString(e);
            return false;
        }
    }
    release();
    q8_todo_.clear();
    return true;
}

bool MuseGlimmerModel::embedding_host(int64_t rows, int64_t K, core::LoadPlan& reads, int file, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find("token_embd.weight");
    const bool shaped = t && t->shape.size() == 2 && (int64_t) t->shape[0] == K && (int64_t) t->shape[1] == rows;
    const bool q8 = shaped && t->type == kTypeQ8_0 && ggml_bytes(t->type, rows, K) != 0 && t->bytes == ggml_bytes(t->type, rows, K);
    const bool fp4 = shaped && t->type == kTypeNvfp4Planes && t->bytes == (uint64_t) nvfp4p::bytes(rows, K) && nvfp4p::fits(rows, K);
    if (!q8 && !fp4) return mat("token_embd", rows, K, reads, file, embd_, err);
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    core::MappedTable table;
    if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt museglimmer", "the token embedding", [&](uint64_t b) { return device_buf(b); }, table, err))
        return false;
    embd_.w = static_cast<const uint8_t*>(table.dev);
    embd_.rows = rows;
    embd_.K = K;
    embd_.scale = nullptr;
    embd_.fmt = q8 ? kernels::wgemm::Format::Q8 : kernels::wgemm::Format::Nvfp4;
    if (table.host) {
        embd_host_ = table.host;
        embd_host_bytes_ = t->bytes;
        if (q8) {
            embd_stage_.reset(new uint8_t[t->bytes]);
            it.host = embd_stage_.get();
            reads.after_reads([this, rows, K](std::string&) {
                const int64_t nb = K / 32;
                uint8_t* const dst = static_cast<uint8_t*>(embd_host_);
                const uint8_t* const src = embd_stage_.get();
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t b = 0; b < nb; ++b) {
                        const uint8_t* blk = src + (r * nb + b) * 34;
                        std::memcpy(dst + r * K + b * 32, blk + 2, 32);
                        std::memcpy(dst + rows * K + (r * nb + b) * 2, blk, 2);
                    }
                embd_stage_.reset();
                return true;
            });
        }
        reads.add(it);
    } else {
        weight_bytes_ += t->bytes;
        reads.add(it);
        if (q8) q8_todo_.push_back({&embd_, load_dev_});
    }
    if (fp4) {
        embd_.scale = small_f32("token_embd.scale", reads, file, err);
        return embd_.scale != nullptr;
    }
    return true;
}

bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv) {
    const size_t kd = (size_t) g.n_kv * g.hd;
    const size_t min_b = host_vmm_alias_bytes(g, context, kv);
    const size_t min_floats = (min_b + sizeof(float) - 1) / sizeof(float);
    const size_t stage_bytes =
        std::max({(size_t) prompt_chunk(g) * (size_t) g.n_embd, ((size_t) context * kd + 1) / 2, min_floats}) * sizeof(float);
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b <= stage_bytes;
}

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8, int rows,
                      bool kv_host_vmm, int kv_stage_slots) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    return attach_bytes(p, context, kv, sessions, drafter, rows, kv_host_vmm, kv_stage_slots) + 256 * kMiB;
}

model::Result MuseGlimmerModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "museglimmer: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    load_dev_ = device_;
    kv_ = kv_type_of(req.kv);
    kv_host_vmm_ = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_)
        return {model::Status::Error, "museglimmer: --kv-resident host requires CUDA host NUMA virtual memory support"};
    if (kv_host_vmm_ && pack_.geo.q8 && (kv_ != KvType::I8 || req.sessions > 1))
        return {model::Status::Error, "museglimmer: Q8 host cache requires INT8 KV and a single session"};
    const Geometry& g = pack_.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    // [split] the cut before the weights: each layer's weights and cells on its card
    if (g.q8 && req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1)
        return {model::Status::Error, "museglimmer: this Q8 build supports one card"};
    cut_ = CardCut{};
    cut_.n_layers = g.n_layers;
    cut_.devices = {device_};
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1) {
        split_want_ = want;
        split_vision_ = vision_room(pack_, req.vision, req.draft && g.draft.layers > 0, kv_host_vmm_ ? want : 0);
        if (!split_open(req.gpus, err)) return {model::Status::Error, err};
    }
    desc_.arch = "museglimmer";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "museglimmer: cannot open " + path};
    const int file = reads.file_fd(fd_);
    q8_todo_.clear();
    reads.after_reads([this](std::string& e) { return q8_to_planes(e); });
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    const int64_t E = g.n_embd, Vr = g.vocab_rows();
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;

    if (pack_.mx8 ? !mx8_mat("token_embd", Vr, E, reads, file, embd_, err) || !mx8_mat("output", Vr, E, reads, file, head_, err)
                  : !embedding_host(Vr, E, reads, file, err) || !mat("output", Vr, E, reads, file, head_, err))
        return fail(err);
    if (embd_.q6k()) return fail("token_embd.weight is Q6_K: the embedding rows are read as NVFP4 or Q8_0 only");
    // [split] the final norm runs in the last layer's ffn_end: on that layer's card
    load_dev_ = device_of(card_of(g.n_layers - 1));
    if (!(output_norm_ = norm("output_norm.weight", false, err))) return fail(err);
    load_dev_ = device_;
    if (req.draft && g.draft.layers > 0 && !load_drafter(reads, file, err, map_selector(g, req, want, kv_))) return fail(err);
    // the window layers' rotary tables for the longest context the model takes (a global layer rotates nothing), on
    // every card
    {
        std::vector<float> lo(rope_lo_floats(g.hd)), hi(rope_hi_floats(g.hd, want));
        rope_tables(g.hd, g.hd / 2, g.rope_base, want, lo.data(), hi.data());
        rope_swa_.clear();
        for (int c = 0; c < cut_.cards(); ++c) {
            load_dev_ = device_of(c);
            float* dl = (float*) device_buf(lo.size() * 4);
            float* dh = (float*) device_buf(hi.size() * 4);
            if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory for the rotary tables");
            rope_swa_.push_back({dl, dh});
        }
    }
    // The five dense Q8 projections are the same size in each layer. Use the ordinary
    // allocation path for mixed formats or if one contiguous reservation cannot be made.
    if (g.q8 && !g.q6k && !pack_.has_stq && !cut_.split() && pack_.find("blk.0.attn_qgkv.weight")) {
        const uint64_t per = plane_span(ggml_bytes(kTypeQ8_0, 2 * (qd + kd), E)) +
                             plane_span(ggml_bytes(kTypeQ8_0, E, qd)) +
                             2 * plane_span(ggml_bytes(kTypeQ8_0, g.n_ff, E)) +
                             plane_span(ggml_bytes(kTypeQ8_0, E, g.n_ff));
        if (per && (uint64_t) g.n_layers <= UINT64_MAX / per) {
            const uint64_t bytes = per * g.n_layers;
            q8_next_ = static_cast<uint8_t*>(device_buf(bytes));
            if (q8_next_) {
                q8_left_ = bytes;
                basalt::log::info("basalt museglimmer", "Q8 layer matrices in one %.1f MiB allocation", (double) bytes / kMiB);
            } else {
                cudaGetLastError();
            }
        }
    }
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        load_dev_ = device_of(card_of(l));
        w.rope = w.sh.window > 0 ? rope_swa_[(size_t) card_of(l)] : rope_full_;
        const uint64_t before = weight_bytes_;
        if (pack_.mx8) {
            if (!mx8_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, err) ||
                !mx8_mat(b + "attn_output", E, qd, reads, file, w.o, err) ||
                !mx8_mat(b + "ffn_gate_up", 2 * (int64_t) g.n_ff, E, reads, file, w.gate_up, err) ||
                !mx8_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
        } else {
            // the attention's four projections: stacked in the pack (attn_qgkv: the release's and a Q8_0-only pack's), or four tensors
            // (attn_q, attn_gate, attn_k, attn_v: the UD mix, each its own type): of one type they are read into one stacked
            // matrix, else each keeps its own format (attn_split)
            bool attn_ok = false;
            if (pack_.find(b + "attn_qgkv.weight")) {
                attn_ok = proj_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, w.stq_qgkv, err);
            } else {
                const std::string an[4] = {b + "attn_q", b + "attn_gate", b + "attn_k", b + "attn_v"};
                const int64_t ar[4] = {qd, qd, kd, kd};
                const TensorRef* t0 = pack_.find(an[0] + ".weight");
                bool same = t0 != nullptr;
                for (int i = 1; i < 4 && same; ++i) {
                    const TensorRef* ti = pack_.find(an[i] + ".weight");
                    same = ti && ti->type == t0->type;
                }
                if (same) {
                    attn_ok = mat_stacked(an, ar, E, reads, file, w.qgkv, err);
                } else {
                    w.attn_split = true;
                    attn_ok = mat(an[0], ar[0], E, reads, file, w.aq, err) && mat(an[1], ar[1], E, reads, file, w.ag, err) &&
                              mat(an[2], ar[2], E, reads, file, w.ak, err) && mat(an[3], ar[3], E, reads, file, w.av, err);
                }
            }
            if (!attn_ok ||
                !proj_mat(b + "attn_output", E, qd, reads, file, w.o, w.stq_o, err) ||
                !proj_mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, w.stq_gate, err) ||
                !proj_mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, w.stq_up, err) ||
                !proj_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, w.stq_down, err))
                return fail(err);
        }
        const bool g_stq = w.stq_gate.blob != nullptr, u_stq = w.stq_up.blob != nullptr, d_stq = w.stq_down.blob != nullptr;
        if (g_stq != u_stq || g_stq != d_stq)
            return fail(b + "ffn: mixed STQ_PAIR1 and NVFP4 within one layer's MLP is not supported");
        layer_bytes_.push_back(weight_bytes_ - before);
        // [split] a layer's attention norm runs in the layer before's ffn_end (layer 0's in the embedding's step): on that
        // layer's card
        load_dev_ = device_of(card_of(std::max(l - 1, 0)));
        w.attn_norm = norm(b + "attn_norm.weight", true, err);
        load_dev_ = device_of(card_of(l));
        if (!w.attn_norm || !(w.post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
            !(w.ffn_norm = norm(b + "ffn_norm.weight", true, err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", true, err)))
            return fail(err);
        if (pack_.mx8 || g.q8) continue;   // The prompt computes the activation scales.
        const bool need_gu_scale = !w.stq_gate.blob || !w.stq_up.blob;
        const bool need_down_scale = !w.stq_down.blob;
        if (need_gu_scale || pack_.find(b + "ffn_gate.input_scale")) {
            if (!(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", reads, file, err))) return fail(err);
        }
        if (need_down_scale || pack_.find(b + "ffn_down.input_scale")) {
            if (!(w.in_down = small_f32(b + "ffn_down.input_scale", reads, file, err))) return fail(err);
        }
    }
    q8_next_ = nullptr;
    q8_left_ = 0;
    if (pack_.has_stq) {
        for (int c = 0; c < cut_.cards(); ++c) {
            const core::OnDevice on(device_of(c));
            stq_dense_prepare_device();
        }
    }
    load_dev_ = device_;

    // [vision] the tower's weights staged in page-locked RAM; it keeps none of the card: a request's pictures borrow their
    // region from the prompt path's buffers (Session::encode_image) and give it back; only what those do not cover of the
    // region stays free beside the caches. What staging leaves on the card (the encoder's kernels, streams and product
    // handle) comes out of the card's spare, which is there for the kernels' modules: at most half of it, so the graphs
    // and scratch allocated after the plan keep the other half.
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const uint64_t asked = (uint64_t) reserve.mib * kMiB;
    uint64_t vision_extra = 0, vision_modules = 0;
    if (req.vision) {
        vision::Geometry vg;
        const core::Json* kv = pack_.file.meta().get("gguf_kv");
        if (!kv || !vision::read_geometry(*kv, g.n_embd, g.rms_eps, vg, err)) return fail("--vision: the pack has no image encoder: " + err);
        const vision::TensorFind find = [this](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
            const TensorRef* t = pack_.find(n);
            if (!t) return false;
            type = t->type, off = t->offset, bytes = t->bytes;
            return true;
        };
        size_t before = 0, after = 0, total = 0;
        basalt::core::gpu_mem_info(&before, &total);
        if (!vis_.stage(vg, fd_, find, err)) return fail("vision: " + err);
        basalt::core::gpu_mem_info(&after, &total);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, asked / 2);
        const int64_t stage_cells = (kv_host_vmm_ || (!cut_.split() && kv_ != KvType::F16)) ? want : 0;
        vision_extra = vision_room(pack_, true, has_drafter(), stage_cells);
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in page-locked RAM (its kernels' %.0f MiB inside the "
                          "card's spare), a request's pictures take %.2f GiB of the card while they are read, %.2f GiB of it lent by "
                          "the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, has_drafter(), pack_.has_stq, stage_cells, pack_.mx8) / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    pools_.clear();
    for (int c = 0; c < cut_.cards(); ++c) pools_.push_back(std::make_unique<core::SharedKvPool>());
    if (cut_.split()) return split_fit(want, vision_extra, vision_modules);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    program::log_vram_reserve("basalt museglimmer", reserve);
    const uint64_t spare = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    card_spare_ = spare;
    pool_spares_ = {spare + vision_extra};
    // what the card holds beside the weights for one conversation of `ctx` tokens: the slots' own buffers, the card's spare and the
    // conversation's cells (the KV pool is whatever is left over that: every other conversation's cells come out of it)
    kv_alias_prompt_ = kv_host_vmm_ && n_sess == 1;
    kv_stage_slots_ = kv_host_vmm_ ? (prompt_aliases_two(g, want, kv_) ? 2 : 1) : 0;
    const int allocated = kv_alias_prompt_ ? 0 : kv_stage_slots_;
    const auto one_conv_at = [&](int64_t ctx) {
        return shared_bytes(g, ctx, kv_, (int) n_sess, has_drafter(), pack_.has_stq, pack_.mx8, verify_rows(), kv_host_vmm_, allocated)
             + spare + vision_extra + kSessionOwn + conv_bytes(g, ctx, kv_, has_drafter(), verify_rows(), kv_host_vmm_);
    };
    // [one card] the context is sized to the room the weights leave instead of refused: --max-context is the ceiling, the start takes
    // the largest context (a multiple of kFitStep) whose conversation fits beside the slots' buffers and the spare, less one
    // session's graphs (attach() keeps that much beside the pool's one whole conversation)
    int64_t ctx = want;
    const uint64_t margin = kSessionGraphs;
    if (one_conv_at(ctx) + margin > free_b) {
        if (kv_host_vmm_)
            return {model::Status::Error, core::refuse_settings("Q8 host context " + std::to_string(want) + " needs " +
                     std::to_string((one_conv_at(ctx) + margin) >> 20) + " MiB after load, " + std::to_string(free_b >> 20) + " available")};
        if (one_conv_at(kFitStep) + margin > free_b)
            return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(one_conv_at(want) >> 20) +
                                                                " MiB, " + std::to_string(free_b >> 20) + " MiB available; not even " +
                                                                std::to_string(kFitStep) + " tokens fit")};
        int64_t lo = kFitStep, hi = want;   // lo fits, hi does not
        while (hi - lo > kFitStep) {
            int64_t mid = lo + (hi - lo) / 2 / kFitStep * kFitStep;
            if (mid <= lo) mid = lo + kFitStep;
            if (mid >= hi) break;
            (one_conv_at(mid) + margin <= free_b ? lo : hi) = mid;
        }
        basalt::log::info("basalt museglimmer", "context auto-fit: --max-context %lld needs %llu MiB beside the weights, %llu MiB are free: "
                          "taking %lld tokens (%d slots)", (long long) want, (unsigned long long) (one_conv_at(want) >> 20),
                          (unsigned long long) (free_b >> 20), (long long) lo, (int) n_sess);
        ctx = lo;
    }
    const uint64_t one_conv = one_conv_at(ctx);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(pack_, kv_, ctx, (int) n_sess, has_drafter(), verify_rows(), gran, 0, -1, true, kv_host_vmm_);
    floor_shapes_ = {floor_shape_};
    if (one_conv + margin > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(ctx) + " needs " + std::to_string(one_conv >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, floor_shape_.plan.conv(ctx)}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extras_ = {laid[0].extra};
    ctx_ = ctx;
    prefix_cells_ = kv_alias_prompt_ && !req.vision
        ? cached_positions(g, kv_, ctx, free_b, one_conv + laid[0].extra) : 0;
    const uint64_t prefix_cost = core::cuda_malloc_bytes(conv_host_bytes(g, prefix_cells_, kv_));
    if (prefix_cells_)
        basalt::log::info("basalt museglimmer", "planned global KV prefix: %lld positions in %.1f MiB on device, host authoritative",
                          (long long) prefix_cells_, (double) prefix_cost / kMiB);
    {
        // the KV one whole conversation takes (the global layers' cells: the window layers' rings are fixed) and what the pool keeps
        // beyond it for the other slots
        uint64_t cells = 0;
        for (int l = 0; l < g.n_layers; ++l)
            if (!g.swa[(size_t) l]) cells += 2 * cell_bytes(g, kv_, false) * (uint64_t) ctx;
        basalt::log::info("basalt museglimmer", "context %lld x %llu slots, %s KV: one whole conversation's cells %.0f MiB (%.1f KiB a position), "
                          "%.0f MiB of the card's %.0f MiB free stay for the pool beyond that%s", (long long) ctx, (unsigned long long) n_sess,
                          kv_name(kv_), (double) cells / (double) kMiB, (double) cells / (double) ctx / 1024.0,
                          (double) (free_b - one_conv - prefix_cost) / (double) kMiB, (double) free_b / (double) kMiB,
                          ctx < want ? " (auto-fit below the requested ceiling)" : "");
    }
    const std::string host_note = embd_host_ ? ", " + std::to_string((double) embd_host_bytes_ / (double) kGiB).substr(0, 4) + " GiB of token embedding in page-locked RAM" : "";
    basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s on the card as the pack stores them (projections%s and head)%s; "
                      "context %lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB, pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : g.q6k ? "Q8_0 + Q6_K" : g.q8 ? "Q8_0" : "NVFP4", embd_host_ ? "" : ", embedding",
                      host_note.c_str(), (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_));
    return {};
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    clear_streams_.assign((size_t) cards, nullptr);
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_streams_[(size_t) c], cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot create a stream"};
    }
    // what one conversation of the whole context maps on card c, its window graphs counted
    const auto one_conv = [&](int c) { return floor_shapes_[(size_t) c].plan.conv(ctx_) + kSessionGraphs; };
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // a slot costs only its own small buffers idle: slots past the first are made while every card's pool keeps one
        // conversation of the whole context
        bool short_of = false;
        for (int c = 0; c < cards && i > 0; ++c) {
            const core::OnDevice on(device_of(c));
            short_of |= pool_room(c) < one_conv(c) + (c == 0 ? kSessionOwn : 0) + floor_extras_[(size_t) c];
        }
        if (short_of) {
            basalt::log::info("basalt museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "museglimmer: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    std::vector<core::KvFloorCheck> floors;
    uint64_t all = 0;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t budget = pool_room(c);
        const core::KvFloorPlan one{1, ctx_, [&, c](int64_t p) { return floor_shapes_[(size_t) c].plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal(cards > 1 ? floor_shapes_[(size_t) c].label : "", one, budget); !e.empty())
            return {model::Status::Error, e};
        kv_pool(c).pool.set_budget(budget);
        all += budget;
        if (kv_floor_ != 0) {
            core::KvFloorShape held = floor_shapes_[(size_t) c];
            std::string e;
            if (!core::hold_kv_floor(kv_pool(c), kv_floor_, held, budget, e, true)) return {model::Status::Error, e};
            floors.push_back({&kv_pool(c), (uint64_t) held.plan.slots * kSessionGraphs});
        }
    }
    if (std::string e; !floors.empty() && !core::check_kv_floors(floors, e)) return {model::Status::Error, e};
    if (kv_host_vmm_) {
        const uint64_t hpb = host_position_bytes();
        basalt::log::info("basalt museglimmer",
                          "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least) and window rings; "
                          "global layers in host NUMA VMM (up to %lld positions/slot, %.1f KiB each, %.2f GiB at full)",
                          (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                          (double) least_ / (double) kMiB, (long long) ctx_, (double) hpb / 1024.0,
                          (double) (hpb * (uint64_t) ctx_) / (double) kGiB);
    } else {
        int64_t positions = INT64_MAX;   // the card that fills first
        for (int c = 0; c < cards; ++c)
            if (const uint64_t pb = position_bytes(c)) positions = std::min(positions, (int64_t) (kv_pool(c).pool.budget() / pb));
        basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                          "%lld positions in all (%.1f KiB each)", (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                          (double) least_ / (double) kMiB, (long long) (positions == INT64_MAX ? 0 : positions), (double) position_bytes() / 1024.0);
    }
    return {};
}

uint64_t MuseGlimmerModel::position_bytes(int card) const {
    if (kv_host_vmm_) return 0;
    return host_position_bytes(card);
}

uint64_t MuseGlimmerModel::host_position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && (card < 0 || card_of(l) == card)) n += 2 * cell_bytes(g, kv_, false);
    return n;
}

// The initial fit includes an allowance for attaching the engine. Recheck
// the actual remainder after attach. Retain the requested reserve (already
// charged by pool_room), a full conversation, all floor extras and headroom
// for graphs and late module loads. Never use this to increase the context.
uint64_t MuseGlimmerModel::prefix_room() const {
    if (!prefix_cells_ || sessions() != 1 || cut_.split() || !kv_alias_prompt_ ||
        floor_shapes_.size() != 1 || floor_extras_.size() != 1 || pool_spares_.size() != 1)
        return 0;
    uint64_t room = pool_room();
    const uint64_t charged[] = {floor_shapes_.front().plan.conv(ctx_), floor_extras_.front(), kPrefixSlack};
    for (uint64_t bytes : charged) {
        if (bytes >= room) return 0;
        room -= bytes;
    }
    return room;
}

uint64_t MuseGlimmerModel::pool_room(int card) const {
    size_t free_b = 0, total_b = 0;
    const core::OnDevice on(device_of(card));
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const uint64_t spare = pool_spares_[(size_t) card];
    return free_b > spare ? free_b - spare : 0;
}

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8);
    return region > lent ? region - lent : 0;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "museglimmer: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = kv_type_of(ask.kv);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    if (split) {
        plan_split_memory(ask, pack, want, kv, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("dflash.") || name.starts_with("v.")) continue;   // drafter below; vision staged in RAM
        if (t.type == kTypeBF16) {   // a norm: its fp32 factors
            c.weights += core::cuda_malloc_bytes(t.bytes * 2);
            continue;
        }
        if (g.q8 && name == "token_embd.weight") {
            p.host.pinned += t.bytes;
            continue;
        }
        if (name.ends_with(".ffn_up.input_scale")) continue;   // the prompt path reads gate's for both
        const bool head = name == "output.weight" && t.type == kTypeQ8_0;
        c.weights += core::cuda_malloc_bytes(head ? ggml_bytes(kTypeQ8_0, head_stride(g), g.n_embd) : t.bytes);
    }
    if (req.draft) c.weights += drafter_card_bytes(pack);
    if (map_selector(g, req, want, kv)) {
        for (const char* name : {"dflash.selector.pred", "dflash.selector.succ"})
            if (const auto* t = pack.find(name); t && t->type == kTypeBF16 && t->bytes == 2ull * g.n_vocab * g.draft.rank) {
                c.weights -= core::cuda_malloc_bytes(t->bytes);
                p.host.pinned += t->bytes;
            }
    }
    c.weights += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const bool drafter = req.draft && g.draft.layers > 0;
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const int64_t stage_cells = (kv_host_vmm || kv != KvType::F16) ? want : 0;
    c.reserve = (uint64_t) reserve.mib * kMiB + vision_room(pack, req.vision, drafter, stage_cells);
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const uint64_t conv = kSessionOwn + conv_bytes(g, want, kv, drafter, rows, kv_host_vmm);
    const auto need_with = [&](int alloc_slots) {
        const uint64_t sh = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
        return sh + c.reserve + conv;
    };
    const core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows,
                                                    core::vmm::supported() ? core::vmm::granularity() : 0, 0, -1, true, kv_host_vmm);
    const int alloc_slots = !kv_host_vmm ? 0
                          : (n_sess == 1 && prompt_aliases_two(g, want, kv)) ? 0
                          : (staging_fits(need_with(2), free_b, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1));
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
    uint64_t need = shared + c.reserve + conv;
    uint64_t prefix_cost = 0;
    c.workspace = shared;
    c.kv_full = conv;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && !kv_host_vmm) c.kv_per_token += 2 * cell_bytes(g, kv, false);
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context";
    } else {
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        if (p.why.empty() && laid.empty()) p.why = "KV allocation plan is empty";
        if (p.why.empty()) {
            need += laid[0].extra;
            if (kv_host_vmm && n_sess == 1 && !req.vision) {
                const int64_t n = cached_positions(g, kv, want, free_b, need);
                prefix_cost = core::cuda_malloc_bytes(conv_host_bytes(g, n, kv));
                c.workspace += prefix_cost;
            }
            c.kv = laid[0].bytes;
        }
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter, rows, kv_host_vmm, alloc_slots) + c.reserve + prefix_cost;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
    if (kv_host_vmm) p.host.pinned += conv_host_bytes(g, want, kv);
}

uint64_t drafter_card_bytes(const Pack& pack) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

}  // namespace basalt::models::museglimmer
