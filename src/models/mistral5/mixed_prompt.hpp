// Place encoded Nano pictures in a mixed read. Adapted from #3668 (GautamtmD).
#pragma once

#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::models::mistral5 {

// Validate the absolute positions once. The ordinary image path records the
// image ID in both token and MTP histories, even on a break or end row.
inline bool image_tokens(const model::PrefillRequest& r, int image, int vocab, std::vector<int32_t>& ids) {
    if (!r.tokens || !r.images || r.n_images <= 0 || r.n_images > r.n_tokens || image < 0 ||
        image >= vocab || r.pos < 0 || r.pos > std::numeric_limits<int64_t>::max() - r.n_tokens) return false;
    int64_t end = r.pos;
    for (int i = 0; i < r.n_images; ++i) {
        const auto& p = r.images[i];
        if (!p.rows || p.n_rows <= 0 || p.pos < end || p.pos > r.pos + r.n_tokens - p.n_rows) return false;
        end = p.pos + p.n_rows;
    }
    ids.assign(r.tokens, r.tokens + r.n_tokens);
    for (int i = 0; i < r.n_images; ++i) {
        const auto& p = r.images[i];
        std::fill_n(ids.data() + (p.pos - r.pos), p.n_rows, image);
    }
    return std::all_of(ids.begin(), ids.end(), [=](int t) { return t >= 0 && t < vocab; });
}

// A short window must consist only of token IDs or only of consecutive
// embedding rows from a single picture. Stop at the first change of kind.
inline const float* image_window(const model::PrefillRequest& r, int64_t start, int width, int& rows) {
    for (int i = 0; i < r.n_images; ++i) {
        const auto& p = r.images[i];
        if (p.pos + p.n_rows <= start) continue;
        if (start < p.pos) {
            rows = (int) std::min<int64_t>(rows, p.pos - start);
            return nullptr;
        }
        rows = (int) std::min<int64_t>(rows, p.pos + p.n_rows - start);
        return p.rows + (size_t) (start - p.pos) * width;
    }
    return nullptr;
}

// A picture can straddle chunk and pass boundaries.
template<class Copy>
inline bool overlay_images(const model::PrefillRequest& r, int64_t start, int rows, int width, Copy copy) {
    for (int i = 0; i < r.n_images; ++i) {
        const auto& p = r.images[i];
        if (p.pos >= start + rows) break;
        const int64_t lo = std::max(start, p.pos);
        const int64_t hi = std::min(start + rows, p.pos + p.n_rows);
        if (hi > lo && !copy(p.rows + (size_t) (lo - p.pos) * width, (int) (lo - start), (int) (hi - lo))) return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
