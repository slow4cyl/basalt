// Narrow prompt screening shared by the Mistral 5 session and its CUDA kernels.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// Screen 128 consecutive prepared rows (four panels) at stride 524288 or
/// 1048576, or one panel at 1048576. The last position is live - 1.
/// Scores must hold 32 rows of stride ld. Scratch is the usual 32-row
/// top-k allocation. Output is rows * 2048 ordered positions. On false
/// nothing is queued and the caller must select the original slice.
bool idx_panel_select(const float* queries, const float* qw, const int32_t* pos, const uint32_t* keys, int rows,
                      int live, float* scores, int ld, int32_t* sel, void* scratch, void* stream);

}  // namespace basalt::models::mistral5
