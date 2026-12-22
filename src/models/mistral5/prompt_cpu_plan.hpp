// Scheduling the smallest late groups against the remaining expert transfers.
#pragma once
#include <algorithm>
#include <bitset>
#include <cstdint>

namespace basalt::models::mistral5 {
constexpr int kPromptWorkers = 15;
constexpr int kHostRows = 8 * kPromptWorkers;
using PromptSet = std::bitset<512>;

// A 3,342,336-byte transfer takes about 58 us at the measured local link
// rate. Charge the observed time until the entire worker batch rejoins,
// including any contention. Only adapt within a single staged read.
struct PromptBudget {
    int copies = 20;
    void observe(int rows, int64_t micros) {
        if (rows <= 0 || rows > kHostRows || micros <= 0) return;
        const int waves = (rows + kPromptWorkers - 1) / kPromptWorkers;
        const int unit = 58 * waves;
        const int need = std::clamp<int64_t>(1 + (micros - 1) / unit, 18, 32);
        // Back off promptly on a slow wave, expand by one step on recovery.
        copies += std::clamp(need - copies, -1, 4);
    }
};

inline PromptSet prompt_cpu_plan(const int32_t* bounds, const PromptSet& late, const PromptBudget* budget = nullptr,
                                 const int32_t* tokens = nullptr, int suffix = -1) {
    const int copies = budget ? budget->copies : 23;
    const int limit = budget && copies < 23 ? 4 : 2;
    int remaining = 0;
    for (int e = 0; e < 512; ++e) remaining += late[e] && bounds[e + 1] > bounds[e];
    PromptSet plan;
    int rows = 0;
    for (int size = 1; size <= limit; ++size) {
        for (int e = 0; e < 512; ++e) {
            if (!late[e] || bounds[e + 1] - bounds[e] != size) continue;
            // Three hits in the last 512 tokens can qualify a staged expert for
            // the next decode. Keep that weight available to retain_copies.
            if (size >= 3 && tokens && suffix >= 0 && tokens[bounds[e + 1] - 3] >= suffix) continue;
            const int waves = (rows + size + kPromptWorkers - 1) / kPromptWorkers;
            // Keep room for the slowest worker in each wave, plus dispatch and the result copies.
            if (rows + size > kHostRows || remaining - 1 < 2 + copies * waves) break;
            plan.set(e);
            --remaining;
            rows += size;
        }
    }
    return plan.count() >= 8 ? plan : PromptSet{};
}

// Omitted experts each occupy exactly one tile. Their bound ranges and destinations never move.
inline void prompt_cpu_omit(const PromptSet& plan, int32_t* pending) {
    int skipped = 0;
    for (int e = 0; e < 512; ++e) {
        skipped += plan[e];
        pending[e + 1] -= skipped;
    }
}
}  // namespace basalt::models::mistral5
