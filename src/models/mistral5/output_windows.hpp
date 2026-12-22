// Decide only how to store the immutable output weights. Sampling and
// verification width do not depend on this choice.
#pragma once

#include <algorithm>

namespace basalt::models::mistral5 {
class OutputWindows {
public:
    bool packed(int rows, int rank, bool wide) {
        // Accumulate the estimated extra projection time in 50 us units.
        // An isolated wide copy can cost less than a round trip between
        // layouts. Only 32 rows can use the larger score arena.
        constexpr int leave = 128, resume = 160;
        if (rows > 16 && !(rows == 32 && wide)) {
            native_ = true;
            debt_ = resume;
            return false;
        }
        const int extra = premium(rows, rank);
        if (native_) {
            debt_ = std::clamp(debt_ + extra, 0, resume);
            if (debt_) return false;
            native_ = false;
        } else {
            debt_ = std::max(0, debt_ + extra);
            if (debt_ >= leave) {
                native_ = true;
                debt_ = resume;
                return false;
            }
        }
        return true;
    }

private:
    // The full 16- and 32-row paths reuse the same weights across every
    // group of eight. Rank zero filters by the minimum probability.
    static int premium(int rows, int rank) {
        if (rows == 32) return rank == 0 ? 1 : rank == 1 ? -1 : rank <= 8 ? 4 : rank <= 24 ? 8 : 18;
        if (rows == 16) return rank == 0 ? -1 : rank == 1 ? -2 : rank <= 8 ? 0 : rank <= 24 ? 2 : 8;
        const int small = rank <= 8 ? 5 : rank <= 24 ? 6 : 7;
        const int large = rank <= 8 ? 6 : rank <= 24 ? 8 : 11;
        return (rows > 8 ? large : 0) + ((rows - 1) % 8 < 4 ? small : large) - 8;
    }

    int debt_ = 0;
    bool native_ = false;
};
}  // namespace basalt::models::mistral5
