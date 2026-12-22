// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/park.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kHostBranch = 0x4d3548;   // complete RAM snapshot with a shared immutable prefix
constexpr int kBranchFormat = 0x4d3542;  // transient, single-session branch
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie

// A trim gives back only whole allocations. A long prompt mapped in one
// extent would pin it all even after parking and moving to a short chat.
// Keep the first grid and then groups of four grids independently trimmable.
// The fixed state, virtual addresses, total rounding and reserve are unchanged.
bool back_prompt(core::PooledKv& kv, core::SharedKvPool& pool, void* stream, int64_t positions,
                 bool solo, bool& refused, std::string& err, uint64_t keep) {
    const int64_t before = kv.backed();
    constexpr int64_t step = 4 * kGridRows;
    const auto grow = [&](int64_t n) {
        if (kv.back(n, pool, stream, refused, err, keep)) return true;
        if (kv.backed() > before) kv.trim(before, pool);
        return false;
    };
    if (!solo || positions - before <= step) return grow(positions);

    // A failed large grow may retry after returning expert copies. Avoid
    // mapping and clearing a prefix when the full request cannot fit yet.
    size_t free = 0, total = 0;
    if (core::gpu_mem_info(&free, &total) != cudaSuccess) {
        (void) cudaGetLastError();
    } else if (free >= keep && kv.growth(positions) <= free - keep) {
        for (int64_t cut = kGridRows; cut <= positions - step; cut = cut < step ? step : cut + step) {
            if (cut > before && kv.growth(cut) && !grow(cut)) return false;
        }
    }
    return grow(positions);
}
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // Return draft and expert copies before using the prompt reserve. The last attempt still keeps the VRAM floor.
    // Restore the expert tables after shrinking or lending, including when the allocation fails.
    core::ExpertTier* const tier = m_.tier();
    const bool has_homes = tier->main_card_homes() > 0;
    KvEnsureState st;
    for (;;) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        const uint64_t keep_free = kv_ensure_keep_free(tier->free_floor(), prompt_room, st);
        if (back_prompt(pk_, pool, stream_, positions, m_.slots() == 1, short_pool, e, keep_free)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        if (m_.experts()->has_draft_copies() || m_.experts()->has_saved_draft()) {
            if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
            continue;
        }
        const KvEnsureStep step = kv_ensure_next_step(st, tier->frozen(), has_homes, tier->partial_lend(), prompt_room);
        if (step == KvEnsureStep::DropPromptRoom) {
            st.keep_prompt = false;
            continue;
        }
        if (step == KvEnsureStep::Refuse) {
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (step == KvEnsureStep::Shrink) {
            tier->shrink();
            st.shrunk = true;
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && tier->lend(pk_.growth(positions) + (st.keep_prompt ? prompt_room : 0))) {
            st.lent = true;
            st.attempt = 2;
        } else {
            std::string r;
            if (st.lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            st.lent = true;
            st.attempt = 3;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    return !st.needs_restore() || prompt_->restore_tier(stream_, err);
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

bool Session::release_cells(int64_t first) {
    auto p = branch_.lock();
    if (!p) {
        shared_end_ = 0;
        return true;
    }
    if (first >= shared_end_) return true;
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !park::preserve(*p, cells_bytes(first),
            [&](uint8_t* dst, size_t n, size_t at) {
                return core::device_copy(dst, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            })) {
        p->valid = false;
        shared_end_ = 0;
        branch_.reset();
        return false;
    }
    shared_end_ = first;
    if (!first) branch_.reset();
    return true;
}

void Session::kv_trim(int64_t positions) {
    prepared_ = {};
    ds_.cached_anchor.clear();
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    if (positions < shared_end_ && !release_cells(positions))
        basalt::log::warn("basalt mistral5", "invalidated a parked branch on a failed trim copy");
    pk_.trim(positions, m_.kv_pool());
    if (!positions || backed_ - positions >= kGridRows) m_.experts()->retry_draft();
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (!save || pos != prepared_.pos) prepared_ = {};
    ds_.cached_anchor.clear();
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    state_view(st, gs_, gconv_, h_last_);
    return {};
}

void Session::state_view(core::RunningState& st, float* state, float* conv, float* last) const {
    st.regions.push_back({state, gs_floats_ * 4});
    st.regions.push_back({conv, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({last, (size_t) g_.n_embd * 4});
    st.stream = stream_;
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    prepared_ = {};
    ds_.cached_anchor.clear();
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    stale_ = false;
    return {};
}

size_t Session::park_cells_bytes(int64_t positions, size_t& full_segments) const {
    const size_t bytes = cells_bytes(positions);
    // Bound the optional prefault reserve to one GiB even at full context.
    // Admission and the RAM guard still account for the entire image.
    full_segments = m_.slots() == 1 ? std::min<size_t>(64, bytes / core::ConversationBuffer::segment_bytes) : 0;
    return bytes;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                      core::ConversationSegmentPool* pool) {
    return save_branch_cells(kv, positions, pool, 0, false);
}

std::shared_ptr<core::ConversationPrefix> Session::park_prefix(int64_t positions, int64_t kept, size_t& unused) const {
    unused = 0;
    if (m_.slots() != 1 || positions <= 0 || positions > backed_) return {};
    auto p = branch_.lock();
    if (!p || !p->host_copy || !p->valid || p->shared) return {};
    // Saving the running state settles the previous window first. Protect
    // its predecessor too, since a new token supplies the preceding MTP key.
    const int64_t start = win_rows_ ? std::min(positions, win_pos_) : positions;
    const size_t n = p->storage.size();
    if (start < 1 || !n || !park::keep_extent(n, park::lendable(positions, kept, cs_, SIZE_MAX)) ||
        n >= cells_bytes(positions)) return {};
    const size_t safe = cells_bytes(std::min(shared_end_, start - 1));
    if (safe < n) {
        // After a late edit, keep the intact rows on a full switch. Avoid
        // pinning more unused data than we would save. A continuation
        // can still earn a new prefix at its own boundary.
        if (kept || safe < n - safe) return {};
        unused = n - safe;
    }
    return p;
}

size_t Session::replaceable_segments(int64_t positions) const {
    return m_.slots() == 1 ? cells_bytes(positions) / core::ConversationBuffer::segment_bytes : 0;
}

model::Result Session::save_branch_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                        core::ConversationSegmentPool* pool, int64_t kept, bool exchanging,
                                        const core::ConversationCharge* funded) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    const size_t before = pool ? pool->bytes() : 0;
    if (funded) {
        size_t unused = 0;
        k.prefix = park_prefix(positions, kept, unused);
        if (pool || !park::retained(*funded, k.prefix.get(), unused))
            return {model::Status::Refused, "mistral5: the funded branch prefix is no longer available"};
    }
    // If a complete shared prefix still belongs to this session, both
    // sides of an exchange contain the very same bytes. The incoming image
    // owns the backing until the outgoing image takes its own reference.
    if (!k.prefix && exchanging && !kept && m_.slots() == 1) {
        auto p = branch_.lock();
        if (p && p->valid && p->shared && p->shared == p->storage.size() &&
            p->shared < cells_bytes(positions) && p->shared <= cells_bytes(backed_))
            k.prefix = std::move(p);
    }
    const size_t fresh = pool && kept && m_.slots() == 1 && branch_.expired()
        ? park::lendable(positions, kept, cs_, before) : 0;
    // For RAM-only snapshots, every segment is materialized. A matching
    // pointer plus the first-dirty boundary proves that the entire prefix
    // still contains the session's bytes. Grow it on a longer continuation.
    auto* workers = m_.slots() == 1 && m_.tier() ? m_.tier()->pool() : nullptr;
    size_t copied = 0;
    if (!pool && (kept || exchanging) && m_.slots() == 1 && !k.prefix) {
        auto p = branch_.lock();
        const size_t want = park::lendable(positions, kept, cs_, SIZE_MAX);
        size_t unused = 0;
        if (auto retained = park_prefix(positions, kept, unused)) {
            k.prefix = std::move(retained);
            if (unused) k.prefix_limit = k.prefix->storage.size() - unused;
        } else if (p && !p->host_copy && p->valid && !p->shared && p->storage.size() >= want &&
                   p->storage.size() <= cells_bytes(shared_end_) && p->storage.size() < cells_bytes(positions)) {
            k.prefix = std::move(p);
        } else if (want && (!p || !p->shared)) {
            k.prefix = std::make_shared<core::ConversationPrefix>();
            k.prefix->storage.resize_for_overwrite(want);
            if (!park::read(k.prefix->storage, cells_, stream_, workers, running_bytes()))
                return {model::Status::Error, "mistral5: reading the branch prefix failed"};
            k.prefix->host_copy = true;
            copied = want;
        }
    }
    const size_t shared = k.prefix ? park::extent(k) : fresh;
    if (fresh) {
        k.prefix = std::make_shared<core::ConversationPrefix>();
        k.prefix->storage.resize_for_overwrite(shared, pool);
        if (before - pool->bytes() != shared)
            return {model::Status::Error, "mistral5: the branch reserve does not hold full segments"};
        k.prefix->shared = shared;
    }
    if (shared) k.format = k.prefix->shared ? kBranchFormat : kHostBranch;
    k.k.resize_for_overwrite(cells_bytes(positions) - shared, pool);
    const size_t warm = pool ? before - pool->bytes() - fresh : 0;
    if (!park::read(k.k, cells_ + shared, stream_, workers, running_bytes(), warm))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    if (shared) {
        branch_ = kv.front().prefix;
        shared_end_ = (int64_t) ((shared + cs_ - 1) / cs_);
        basalt::log::info("basalt mistral5", "park branch: shared=%zu copied=%zu kept=%lld exchange=%d",
                          shared - copied, kv.front().k.size() + copied, (long long) kept, int(exchanging));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    prepared_ = {};
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t bytes = cells_bytes(positions);
    const bool host = kv.size() == 1 && kv[0].format == kHostBranch;
    const bool partial = host || (kv.size() == 1 && kv[0].format == kBranchFormat);
    if (!host && kv.size() == 1 && kv[0].prefix_limit)
        return {model::Status::Error, "mistral5: only a host branch can have a short prefix"};
    if (host && (!kv[0].prefix || kv[0].prefix->shared))
        return {model::Status::Error, "mistral5: a host branch is incomplete"};
    if (kv.size() != 1 || kv[0].cells != positions || kv[0].head_dim != cs_ ||
        (partial ? !park::usable(kv[0], bytes, cells_bytes(backed_), branch_)
                 : kv[0].format != kCellFormat || kv[0].prefix || kv[0].k.size() < bytes))
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    // Pointer identity plus the write/trim boundary proves these cells
    // still match. Revoke that proof before copying in case a write fails.
    const size_t unchanged = host && m_.slots() == 1 && kv[0].prefix->host_copy && branch_.lock() == kv[0].prefix
        ? std::min(park::extent(kv[0]), cells_bytes(std::min(backed_, shared_end_))) : 0;
    if (shared_end_ && (host || !partial || branch_.lock() != kv[0].prefix) && !release_cells(0))
        return {model::Status::Error, "mistral5: preserving a branch before restore failed"};
    const auto copy = [&](const uint8_t* p, size_t n, size_t at) {
        return cudaMemcpyAsync(cells_ + at, p, n, cudaMemcpyHostToDevice, stream_) == cudaSuccess;
    };
    // A pageable H2D can return while its tail is still in flight, even
    // on a discrete GPU. Finish the session stream before releasing the
    // host image or re-arming the identity proof, also on a partial error.
    const bool copied = partial ? park::restore(kv[0], copy, unchanged) : kv[0].k.visit(0, bytes, copy);
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !copied)
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    // A complete restore established identity even after a conversation
    // switch. Re-arm the same first-write and unmap checks used after save.
    if (host && m_.slots() == 1) {
        branch_ = kv[0].prefix;
        shared_end_ = (int64_t) ((park::extent(kv[0]) + cs_ - 1) / cs_);
        if (unchanged)
            basalt::log::info("basalt mistral5", "restore branch: unchanged=%zu copied=%zu", unchanged, bytes - unchanged);
    }
    return {};
}

}  // namespace basalt::models::mistral5
