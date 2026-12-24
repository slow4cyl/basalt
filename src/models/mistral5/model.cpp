// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <variant>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
// The tier's admission and eviction policy (core::ExpertTierSpec), the set the other expert-cache models run.
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
// The main card's copies by layer (core::ExpertTierSpec::layer_weights): the 28 routed layers, then the MTP block. The early
// layers route more widely and miss far more often (at equal copies layers 0-5 give 43% of the CPU's expert work). Derived
// from plain decode routing traces of coding, tool-call, document and chat prompts (not the bench fixtures): per layer, the
// misses an LRU of each size leaves, the copies given 16 at a time where they save the most, and half of that move kept
// (0.5 + 0.5 x copies over their mean), the way the other 512-expert models' tables were made. The MTP block's drafts run
// every step and skip an expert that is off the card, so it keeps all of its experts there.
constexpr float kLayerSlotWeights[29] = {1.412f, 1.412f, 1.412f, 1.265f, 1.353f, 1.294f, 1.0f,   0.971f, 1.088f, 0.824f,
                                         0.882f, 0.824f, 0.912f, 0.853f, 1.0f,   0.735f, 0.971f, 0.794f, 1.059f, 1.0f,
                                         0.941f, 0.735f, 0.794f, 0.794f, 0.824f, 0.824f, 0.971f, 1.059f, 1.9f};
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (stream_) cudaStreamSynchronize(stream_);
    batch_.reset();
    prompt_.reset();
    for (cudaEvent_t e : {fork_ev_, join_ev_})
        if (e) cudaEventDestroy(e);
    if (side_) cudaStreamDestroy(side_);
    if (stream_) cudaStreamDestroy(stream_);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tier_.get(); }

bool Mistral5Model::experts_off() const { return experts_ && experts_->off_card(); }

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
bool Mistral5Model::draft_vocab(std::string& err) {
    std::string path = draft_vocab_file();
    const bool given = !path.empty();
    if (path == "none") return true;
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string note;
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) {
        err = "--draft-vocab " + path + ": " + e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    ids.resize(ids.size() / 16 * 16);
    // The initial gather requires valid indices. The solo screen masks the spare rows after that gather:
    // a repeated token loses an argmax tie but still contributes to the softmax and the shortlist.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_.K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_ = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_ = {w, n, K};
    dmap_ = map;
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}

bool Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (!head_valid_) return false;
    if (!dctx_.on() || !head_screen_) return true;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    const cudaStream_t s = (cudaStream_t) stream;
    if (prompt) {
        const int64_t prior = dctx_.rows();
        dctx_.prompt(prompt, n);
        // prompt() may release every occupied row, including when it queues nothing new.
        // Invalidate those IDs before publishing the replacement rows on this same stream.
        if (prior && !dctx_.rows() && slots_ == 1 && !batch_rows_ &&
            cudaMemsetAsync(dmap_ + dbase_, 0xff, (size_t) prior * sizeof(*dmap_), s) != cudaSuccess)
            return false;
    }
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return true;
    const int64_t k = (int64_t) ids.size(), rb = (int64_t) mx8_bytes(1, head_.K);
    // the rows first, then the map: a draft read in between scores a token's row as its old token, some token's own row
    // staged in page-locked memory at the rows' own offset, so the copy never holds the host back
    std::copy(ids.begin(), ids.end(), dctx_host_ + (at - dbase_));
    if (cudaMemcpyAsync(dctx_ids_ + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s) != cudaSuccess)
        return false;
    const int32_t* from = dctx_ids_ + (at - dbase_);
    uint8_t* to = const_cast<uint8_t*>(dhead_.w) + at * rb;
    if (head_packed_)
        kernels::mx_head_take(head_.w, from, (int) k, to, s);
    else
        kernels::gather_rows(head_.w, rb, from, k, to, s);
    basalt::kernels::mx_screen_pack_rows(dhead_.w, (int) head_.K, dhead_.rows, at, k, head_screen_, s);
    return cudaMemcpyAsync(dmap_ + at, dctx_ids_ + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
}

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

namespace {

// Single dense allocation from RBozydar's #4329. Collect only validated weights
// the loader actually uses. Every destination belongs to the fixed-size block
// array or the model itself. No second tensor list to keep in sync with MTP.
class DensePlan {
    using Field = std::variant<const uint8_t**, const uint16_t**, const float**>;
    struct Slice {
        const TensorRef* tensor;
        uint64_t offset;
        Field field;
    };
    const Pack& pack_;
    std::string& err_;
    std::vector<Slice> slices_;
    uint64_t bytes_ = 0;

    bool add(const TensorRef* t, Field field) {
        constexpr uint64_t mask = 255;
        if (!t->bytes || t->bytes > std::numeric_limits<uint64_t>::max() - mask - bytes_) {
            err_ = "invalid dense tensor size for " + t->name;
            return false;
        }
        slices_.push_back({t, bytes_, field});
        bytes_ += (t->bytes + mask) & ~mask;
        return true;
    }
public:
    DensePlan(const Pack& pack, std::string& err) : pack_(pack), err_(err) {}
    uint64_t bytes() const { return bytes_; }

    void queue(void* base, core::LoadPlan& reads, int file, int device) const {
        for (const Slice& s : slices_) {
            core::LoadItem it;
            it.file = file;
            it.off = s.tensor->offset;
            it.bytes = s.tensor->bytes;
            it.dev = static_cast<uint8_t*>(base) + s.offset;
            it.device = device;
            std::visit([&]<class T>(const T** field) { *field = static_cast<const T*>(it.dev); }, s.field);
            reads.add(it);
        }
    }

    bool small(const std::string& name, uint64_t count, const float*& dst) {
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != kTypeF32 || count > UINT64_MAX / 4 || t->bytes != count * 4) {
            err_ = name + (t ? " is not F32 of " + std::to_string(count) + " values" : " is missing");
            return false;
        }
        return add(t, &dst);
    }

    bool mx8(const std::string& name, int64_t rows, int64_t K, Mx8& m) {
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != kTypeMxfp8 || K <= 0 || rows <= 0 || K % 128 || rows % 16 ||
            (uint64_t) rows > UINT64_MAX / 132 / (uint64_t) (K / 128) || t->bytes != mx8_bytes(rows, K)) {
            err_ = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
            return false;
        }
        m = {nullptr, rows, K};
        return add(t, &m.w);
    }

    bool bf16(const std::string& name, int64_t rows, int64_t K, Bf16& m) {
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != kTypeBF16 || rows <= 0 || K <= 0 || (uint64_t) rows > UINT64_MAX / 2 / (uint64_t) K ||
            t->bytes != (uint64_t) rows * K * 2) {
            err_ = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
            return false;
        }
        m = {nullptr, rows, K};
        return add(t, &m.w);
    }

    bool ports(const std::string& b, const char* port, Ports& p) {
        const std::string n = b + port;
        return small(n + "_read", kStreams, p.read) && small(n + "_write", kStreams, p.write) &&
               small(n + "_retain", kStreams, p.retain);
    }

    bool sdsa(const std::string& b, SdsaWeights& w) {
        const Geometry& g = pack_.geo;
        const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
        const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
        return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, w.qkv) && mx8(b + "attn_out", E, qd, w.out) &&
               mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, w.idx_q) && bf16(b + "idx_kw", kw_rows, E, w.idx_kw) &&
               small(b + "idx_q_norm", E, w.q_norm) && small(b + "idx_q_norm_b", E, w.q_norm_b) &&
               small(b + "idx_k_norm", g.idx_dim, w.k_norm) && small(b + "idx_k_norm_b", g.idx_dim, w.k_norm_b);
    }

    bool moe(const std::string& b, int layer, MoeWeights& w) {
        const Geometry& g = pack_.geo;
        const int64_t E = g.n_embd, LT = g.n_latent;
        w.layer = layer;
        const TensorRef* up = pack_.find(b + "shexp_up");
        const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
        return small(b + "moe_norm", E, w.norm) && small(b + "moe_router_bias", g.n_expert, w.bias) &&
               small(b + "moe_lat_norm", LT, w.lat_norm) && bf16(b + "moe_router", g.n_expert, E, w.router) &&
               bf16(b + "moe_lat_down", LT, E, w.lat_down) && bf16(b + "moe_lat_up", E, LT, w.lat_up) &&
               mx8(b + "shexp_up", sf, E, w.sh_up) && mx8(b + "shexp_down", E, sf, w.sh_down);
    }
};

}  // namespace

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    flags_ = req;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (pack_.geo.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) pack_.geo.n_moe);
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer)
        return fail("a second card runs in --gpu-mode peer only");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    DensePlan dense(pack_, err);
    if (!dense.mx8("output", V, E, head_) || !dense.small("output_norm", E, output_norm_) ||
        !dense.small("readout", kStreams, readout_))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        if (w.b.kind == Kind::Mlp) {
            if (!dense.small(b + "ffn_norm", E, w.ffn_norm) || !dense.ports(b, "ffn", w.ffn) ||
                !dense.mx8(b + "ffn_up", g.n_ff, E, w.up) || !dense.mx8(b + "ffn_down", E, g.n_ff, w.down))
                return fail(err);
            continue;
        }
        if (!dense.small(b + "attn_norm", E, w.attn_norm) || !dense.ports(b, "attn", w.attn)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!dense.mx8(b + "gdp_in", in_rows, E, d.in) || !dense.mx8(b + "gdp_out", E, gs.out_cols(), d.out) ||
                !dense.bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, d.ab) ||
                !dense.small(b + "gdp_conv", (uint64_t) gs.conv_cols() * gs.conv, d.conv) ||
                !dense.small(b + "gdp_a_log", gs.heads, d.a_log) || !dense.small(b + "gdp_dt_bias", gs.heads, d.dt_bias) ||
                !dense.small(b + "gdp_norm", gs.out_cols(), d.norm))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!dense.sdsa(b, w.sdsa)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!dense.small(b + "ffn_norm", E, w.ffn_norm) || !dense.ports(b, "ffn", w.ffn) ||
                !dense.small(b + "moe_read", kStreams, w.moe.read) || !dense.moe(b, w.b.moe, w.moe))
                return fail(err);
        }
    }
    const bool want_mtp = g.mtp_layers > 0 && req.spec >= 2;
    if (want_mtp) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        if (!dense.small(b + "enorm", E, m.enorm) || !dense.small(b + "hnorm", E, m.hnorm) ||
            !dense.small(b + "norm", E, m.norm) || !dense.small(b + "attn_norm", E, m.attn_norm) ||
            !dense.small(b + "ffn_norm", E, m.ffn_norm) || !dense.mx8(b + "eh_proj", E, 2 * E, m.eh) ||
            !dense.sdsa(b, m.sdsa) || !dense.moe(b, g.n_moe, m.moe))
            return fail(err);
    }

    weight_bytes_ = dense.bytes();
    void* const base = device_buf(weight_bytes_);
    if (!base) return fail("out of device memory for dense weights");
    dense.queue(base, reads, file, device_);
    if (want_mtp) {
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
        if (!draft_vocab(err)) return fail(err);
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = dmap_ ? dhead_.rows : V;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_ = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
            return fail("the draft head's 2-bit copy: " + std::to_string(basalt::kernels::mx_screen_bytes((int) E, dv) >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "draft head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) dv,
                          (double) basalt::kernels::mx_screen_bytes((int) E, dv) / (1 << 20));
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights staged in page-locked RAM, or with --vision-stream streamed from the model file;
    // an encode borrows its buffers from the expert tier's slots
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, req.vision_stream, err)) return fail("vision: " + err);
        if (req.vision_stream)
            basalt::log::info("basalt mistral5", "image encoder: %.2f GiB of weights streamed from the model file a layer at a time, a picture takes %.2f GiB of the card "
                              "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB);
        else
            basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                              "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    if (req.kv_floor != 0) return fail("--kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor");
    slots_ = std::max(1, req.sessions);
    batch_rows_ = slots_ > 1 ? std::max(kRows, model::batch_window_rows(slots_, drafts_ + 1, kBatchCap)) : 0;
    // the KV pool: one conversation of the whole context's cells and every slot's own state (a few allocation granules
    // each beside). The start's placement leaves room for one slot's (continuous.md): the others' map as they run, out of
    // the expert tier's slots when the card is short (Session::ensure), unless the tier is frozen and cannot give any up:
    // then every slot's state is left free at the start.
    const uint64_t cells = cell_bytes(g, kv_, mtp_) * (uint64_t) want + (uint64_t) slots_ * (4ull << 20);
    kv_pool_.pool.set_budget(cells + (uint64_t) slots_ * slot_bytes(g, mtp_, slots_ == 1 ? kSoloRows : kRows));
    const uint64_t need = cells + core::policy::slot_state_room(slot_bytes(g, mtp_, slots_ == 1 ? kSoloRows : kRows), slots_, req.diag_tier_frozen) +
                          batch_bytes(g, batch_rows_, want) + kModuleRoom;
    reserve_mib_ = reserve.mib;
    basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f, a slot's state %.0f), shared scratch %.0f MiB",
                      slots_, slots_ > 1 ? "s" : "", (double) kv_pool_.pool.budget() / 1048576.0, (double) cells / 1048576.0,
                      (double) slot_bytes(g, mtp_, slots_ == 1 ? kSoloRows : kRows) / 1048576.0, (double) batch_bytes(g, batch_rows_, want) / 1048576.0);
    if (need + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) +
                                                            " MiB available; lower --max-context or use --kv int8")};
    ctx_ = want;
    if (!open_tier(req, need, free_b, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Fp8 ? "fp8" : "int8", mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

bool Mistral5Model::resident_sectors(const model::LoadRequest& req) const {
    const Geometry& g = pack_.geo;
    return slots_ == 1 && mtp_ && req.gpus.cards.size() <= 1 && g.n_moe == 28 &&
           pack_.experts.size() == 29 && g.n_expert == 512 && g.n_used == 10 &&
           (req.expert_cache <= 0 || (req.expert_cache == 5974 && req.diag_tier_frozen));
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads,
                              std::string& err) {
    (void) free_b;
    const Geometry& g = pack_.geo;
    uint64_t slot = 0;
    for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.mxfp4_read_layers = resident_sectors(req) ? g.n_moe : 0;
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (req.gpus.cards.size() == 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
        req.peer_reserve_mib == model::flag_default::peer_reserve_mib && !req.resident_budget && req.diag_tier_ram < 0) {
        const uint64_t unit = slot * layers;
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes = core::host_vmm_peer_reserve(req.gpus.cards[1].device, req.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    }
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)   // the drafter's block last
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
    if (g.mtp_layers > 0 && layers == g.n_moe) {   // no drafter: the profile still ranks the drafter's layer too, which the tier drops
        s.profile_layers = g.n_moe + 1;
        s.profile_layer_lo = 0;
    }
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = need;
    const bool solo = slots_ == 1 && req.gpus.cards.size() <= 1;
    res.homes = need;
    if (!solo || req.expert_cache <= 0) {
        // In solo automatic mode borrow the extensions for a 4K pass at full context.
        // Explicit solo placement still takes its requested slots or fails.
        const uint64_t scratch = PromptPath::reserve_bytes(g, ctx_, solo) + (solo ? 128 * kMiB : 0);
        res.homes += scratch;
        res.per_off = 2 * slot;
        if (solo)
            basalt::log::info("basalt mistral5", "automatic homes: %d prompt rows, %llu MiB scratch plus two staging layers",
                              (int) std::min<int64_t>(ctx_, PromptPath::kStagedRows), (unsigned long long) (scratch >> 20));
    }
    // attach() still needs the full sum for plan_ext(). On reclaim the session is already
    // backed, so a copies-only tier needs just the module allowance above its free floor.
    res.beside_homes = (solo ? need : res.homes) - kModuleRoom;
    res.modules = kModuleRoom;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    const auto& geo = pack_.geo;
    const bool sectors = resident_sectors(req);
    if (!tier_->attach(err) || (sectors && !tier_->resident_mxfp4(geo.n_moe, err)) ||
        !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, req.expert_cache <= 0, err)))
        return {model::Status::Error, "mistral5: " + err};
    // Keep room for prompt buffers beside permanent homes until KV growth needs it. With copies only, a prompt can
    // borrow the copies directly. Shrinking copies frees space across all layers while staging uses just two layers.
    const bool solo = slots_ == 1 && req.gpus.cards.size() <= 1;
    prompt_reserve_bytes_ = prompt_loan_slot_ = 0;
    if (tier_->main_card_homes() > 0) {
        int max_off = 0;
        const int layers = (int) pack_.experts.size();
        for (int l = 0; l < layers; ++l) {
            int off = 0;
            for (int e = 0; e < pack_.geo.n_expert; ++e)
                off += tier_->locate(l, e).dev == nullptr;
            max_off = std::max(max_off, off);
        }
        if (solo && req.expert_cache <= 0 && !tier_->frozen()) {
            // With the extensions closed, two more sets of off-card rows may need
            // staging. Count them up front and credit only currently open copies.
            max_off = std::max(max_off, pack_.geo.n_expert - tier_->main_card_homes());
            prompt_loan_slot_ = stage_slot_;
            for (const auto& l : pack_.experts) prompt_loan_slot_ = std::min<uint64_t>(prompt_loan_slot_, l.blob_bytes);
        }
        prompt_reserve_bytes_ = PromptPath::reserve_bytes(pack_.geo, ctx_, solo) + 2ull * (uint64_t) max_off * stage_slot_;
        basalt::log::info("basalt mistral5", "prompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                          (double) prompt_reserve_bytes_ / 1048576.0, max_off, max_off == 1 ? "" : "s");
    }
    if (dmap_) {   // the head's rows are on the card now
        kernels::gather_rows(head_.w, (int64_t) mx8_bytes(1, head_.K), dmap_, dhead_.rows, const_cast<uint8_t*>(dhead_.w), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's rows did not copy"};
        if (head_screen_ && slots_ == 1 && !batch_rows_ &&
            cudaMemset(dmap_ + dbase_, 0xff, (size_t) dctx_.cap() * sizeof(*dmap_)) != cudaSuccess)
            return {model::Status::Error, "mistral5: the spare draft rows could not be masked"};
    }
    if (head_screen_) {   // the draft head is on the card now
        basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's copy failed"};
    }
    if (!shared_init(err)) return {model::Status::Error, "mistral5: " + err};
    if (sectors && geo.n_embd == 3072 && geo.n_ff == 12288 && batch_->solo.R == kSoloRows) {
        // This is the only writer. Use the idle index scratch before the
        // first session and retain a single copy of every matrix.
        const auto pair = [this](Mx8& m) {
            Work& w = batch_->solo;
            return m.rows == 3072 && kernels::native_mxfp8_pairs(const_cast<uint8_t*>(m.w), (int) m.K, w.scores,
                                                                w.score_cap * sizeof(float), m.pairs);
        };
        for (BlockWeights& b : blocks_) {
            // The single-input layout also saves reads on the denser shared
            // projections. Keep the original matrix on any layout fallback.
            const int layer = b.moe.layer;
            if ((b.b.kind == Kind::Mlp && !pair(b.down)) ||
                (layer >= 0 && layer < 28 && b.moe.sh_down.K == 4096 && !pair(b.moe.sh_down)))
                return {model::Status::Error, "mistral5: cannot arrange the resident down projections"};
        }
        if (cudaDeviceSynchronize() != cudaSuccess)
            return {model::Status::Error, "mistral5: cannot finish arranging the resident down projections"};
    }
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    if (sectors && req.expert_cache <= 0 && !experts_->prepare_copies(stream_, err))
        return {model::Status::Error, "mistral5: " + err};
    // Inspect only after placement. A different checkpoint may not compress
    // to the native size. Preflight is read-only on the original matrix.
    const char* bound = std::getenv("BASALT_NANO_HEAD");
    Work& solo_work = batch_->solo;
    if (bound && std::strcmp(bound, "1") == 0 && slots_ == 1 && !batch_rows_ && req.gpus.cards.size() <= 1 &&
        head_.K == 3072 && head_.rows == 262144 && !head_.pairs && mtp_ && dmap_ && solo_work.R == kSoloRows &&
        solo_work.score_cap >= (1 << 23)) {
        int device = 0, major = 0, minor = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
            return {model::Status::Error, "mistral5: could not query the device for the output head"};
        if (major == 12 && minor == 0) {
            if (!kernels::mx_head_layout(const_cast<uint8_t*>(head_.w), output_norm_, solo_work.scores, solo_work.score_cap * sizeof(float),
                                         true, true, head_capable_, stream_))
                return {model::Status::Error, "mistral5: checking the output head failed"};
            basalt::log::info("basalt mistral5", "%s", head_capable_ ? "output head: in-place filter with native verification"
                                                                    : "output head: keeping native layout for this pack");
        }
    }
    return {};
}

bool Mistral5Model::select_head(bool packed, std::string& err) {
    if (!head_valid_ || (packed && !head_capable_)) {
        err = "unavailable output head layout";
        return false;
    }
    if (packed == head_packed_) return true;
    // The solo stream is ordered after the previous use of logits, before
    // the next forward. A conversion error can leave the matrix half-written.
    // Fail closed until the model is reloaded, even on a later request.
    Work& w = batch_->solo;
    bool supported = false;
    head_valid_ = false;
    if (!kernels::mx_head_layout(const_cast<uint8_t*>(head_.w), output_norm_, w.scores, w.score_cap * sizeof(float),
                                 packed, false, supported, stream_) || !supported) {
        err = "could not switch output head layout, reload the model";
        return false;
    }
    head_packed_ = packed;
    head_valid_ = true;
    return true;
}

uint64_t Mistral5Model::prompt_room() const {
    uint64_t held = prompt_->held_bytes();
    if (prompt_loan_slot_) {
        const int64_t permanent = (int64_t) pack_.experts.size() * tier_->main_card_homes();
        held += (uint64_t) std::max<int64_t>(0, tier_->slots() - permanent) * prompt_loan_slot_;
    }
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

}  // namespace basalt::models::mistral5
