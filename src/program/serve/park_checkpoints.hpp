#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace basalt::program::serve {

// A strong reference pins the admitted allocation across eviction and
// capture. A partially usable prefix and a warm segment pool still pay the
// previous peak charge. No part of the session's live state is discounted.
inline core::ConversationCharge funded_cells(const core::ConversationPrefix* p, size_t unused, size_t warm, size_t peak) {
    if (!p || !p->host_copy || p->shared || !p->valid || unused || warm) return {};
    const size_t bytes = p->storage.size();
    if (!bytes || bytes >= peak) return {};
    return {bytes, p};
}

// A full switch discards every checkpoint. A local rewind mounts the checkpoint at kept
// and invalidates only longer ones. Restrict moves to buffers that charge exactly as a copy.
inline bool can_handoff_checkpoints(const std::vector<core::ConversationCheckpoint>& checks, int64_t kept) {
    if (kept < 0) return false;
    bool mount = kept == 0, longer = false;
    for (const auto& c : checks) {
        if (c.ids.empty() || c.state_a.empty() ||
            c.bytes() != c.ids.size() * sizeof(int32_t) + c.state_a.size()) return false;
        mount |= c.ids.size() == static_cast<size_t>(kept);
        longer |= c.ids.size() > static_cast<size_t>(kept);
    }
    return mount && longer;
}

// The cache charges vector capacity, including any unused positions.
inline size_t parked_count(const std::vector<core::ConversationCheckpoint>& chain) {
    return (size_t) std::count_if(chain.begin(), chain.end(), [](const auto& c) { return !c.live_pass; });
}

// Capture has finished and all host saves have settled. Preserve the checkpoint order even
// when newer checkpoints are shorter. Empty IDs mark exactly the slots exchanged below.
inline bool put_ram_image(core::ConversationCache& cache, core::SavedConversation&& image,
                          core::ConversationCharge held, std::vector<core::ConversationCheckpoint>* give,
                          size_t& bytes, int64_t kept = 0) {
    static_assert(std::is_nothrow_swappable_v<core::ConversationCheckpoint>);
    auto& parked = image.checkpoints;
    if (give) {
        parked.reserve(parked_count(*give));
        // Finish every allocation and copy before taking ownership from the live session.
        for (const auto& c : *give) {
            if (c.live_pass) continue;
            if (kept > 0 && c.ids.size() <= static_cast<size_t>(kept)) parked.push_back(c);
            else parked.emplace_back();
        }
    }
    // Temporary pass states stay live, including a pass used as the mount.
    // Other entries keep their original order. Swapping a regular checkpoint
    // with an empty one leaves live_pass false on each side, even on refusal.
    const auto exchange = [&](bool restore) noexcept {
        if (!give) return;
        size_t i = 0;
        for (auto& c : *give) {
            if (c.live_pass) continue;
            if (restore ? c.ids.empty() : parked[i].ids.empty()) std::swap(parked[i], c);
            ++i;
        }
    };
    exchange(false);
    const auto restore = [&]() noexcept { exchange(true); };
    bytes = image.bytes();
    bool stored;
    try {
        stored = cache.put(std::move(image), held);
    } catch (...) {
        restore();
        throw;
    }
    if (!stored) restore();
    else if (give) std::erase_if(*give, [](const auto& c) { return c.ids.empty(); });
    return stored;
}

}  // namespace basalt::program::serve
