// Scheduling the smallest late groups against the remaining expert transfers.
#pragma once
#include <bitset>
#include <cstdint>

namespace basalt::models::mistral5 {
constexpr int kPromptWorkers = 15;
constexpr int kHostRows = 8 * kPromptWorkers;
using PromptSet = std::bitset<512>;

inline PromptSet prompt_cpu_plan(const int32_t* bounds, const PromptSet& late) {
    int remaining = 0;
    for (int e = 0; e < 512; ++e) remaining += late[e] && bounds[e + 1] > bounds[e];
    PromptSet plan;
    int rows = 0;
    for (int size = 1; size <= 2; ++size) {
        for (int e = 0; e < 512; ++e) {
            if (!late[e] || bounds[e + 1] - bounds[e] != size) continue;
            const int waves = (rows + size + kPromptWorkers - 1) / kPromptWorkers;
            // Keep room for the slowest worker in each wave, plus dispatch and the result copies.
            if (rows + size > kHostRows || remaining - 1 < 2 + 23 * waves) break;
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
