#pragma once

#include "../../runtime/hip-switches.h"
#include "../../models/gfx1151.h"

static void baikai_select_tile(const ggml_tensor * src0, const ggml_tensor * dst, const ggml_tensor * ids,
                               bool ranked_ids, int cc, int64_t tokens, size_t smpbo, int & J_best, int & nthreads_best) {
    if (!baikai::use_fixed_mmq() || cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0)) {
        return;
    }
    const auto * shape = src0->ne;
    const bool dense = !ids && src0->type == GGML_TYPE_Q8_0 && shape[2] == 1 &&
                       baikai::dense_shape(shape[0], shape[1]);
    const bool down = ranked_ids && src0->type == GGML_TYPE_Q5_K && shape[2] == 256 && ids->ne[0] == 8 &&
                      baikai::expert_shape(shape[0], shape[1], false);
    const int tile = baikai::preferred_tile(dense, down, tokens);
    if (tile != 0) {
        const auto config = ggml_cuda_mmq_get_config(src0->type, tile, false, cc, GGML_PREC_Q8);
        if (mmq_get_nbytes_shared(config, cc) <= smpbo) {
            J_best = tile;
            nthreads_best = config.nthreads;
        }
    }
}
