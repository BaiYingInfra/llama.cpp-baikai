#pragma once

#include "ggml.h"
#include <cstdint>

// Match tensor geometry, never a repository name or a model alias.
namespace baikai {

constexpr bool concat_shape(int64_t tokens, int64_t channels, bool linux_hip) {
    return tokens >= 33 && tokens <= (linux_hip ? 4096 : 1024) &&
           (channels == 8192 || (linux_hip && channels == 10240));
}

constexpr bool reduction_shape(int64_t tokens, int64_t width, int64_t top_k, bool linux_hip) {
    return width == 2048 && top_k == 8 && tokens >= 33 && tokens <= (linux_hip ? 2048 : 1024);
}

// Generic MUL_MAT_ID tensors may have -1 slots. Only an argsort prefix
// provides distinct in-range IDs without reading the tensor back from the GPU.
inline bool ranked_ids(const ggml_tensor * ids, int64_t experts) {
    if (!ids || ids->type != GGML_TYPE_I32 || ids->op != GGML_OP_VIEW || ids->view_offs != 0) {
        return false;
    }
    const ggml_tensor * order = ids->src[0];
    return order && order->op == GGML_OP_ARGSORT && order->ne[0] == experts &&
           ids->nb[0] == sizeof(int32_t) && ids->nb[1] == order->nb[1];
}

constexpr bool group_top8(bool ranked, int64_t experts, int64_t top_k, int64_t tokens, bool tiles_by_col) {
    return ranked && experts == 256 && top_k == 8 && tokens >= 33 && tokens <= 2048 && !tiles_by_col;
}

constexpr bool dense_shape(int64_t cols, int64_t rows) {
    return (cols == 2048 && (rows == 512 || rows == 4096 || rows == 8192)) ||
           ((cols == 512 || cols == 4096) && rows == 2048);
}

constexpr bool expert_shape(int64_t cols, int64_t rows, bool gate_up) {
    return gate_up ? cols == 2048 && rows == 512 : cols == 512 && rows == 2048;
}

constexpr int preferred_tile(bool dense, bool down, int64_t tokens) {
    return tokens < 512 || tokens > 2048 ? 0 : dense ? 80 : down ? (tokens <= 1024 ? 32 : 64) : 0;
}

} // namespace baikai
