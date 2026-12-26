#pragma once

#include "../../runtime/hip-switches.h"
#include "../../models/gfx1151.h"

static bool baikai_columns_first(const ggml_backend_cuda_context & ctx, const ggml_tensor * experts,
                                 const ggml_tensor * expert_scale, const ggml_tensor * weights, const ggml_tensor * dst) {
    static const bool enabled = baikai::read_switch("BAIKAI_PARITY_REDUCTION");
    return enabled && experts->type == GGML_TYPE_F32 &&
        ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 &&
        baikai::reduction_shape(experts->ne[2], experts->ne[0], experts->ne[1], baikai::linux_hip) &&
        experts->ne[3] == 1 &&
        weights->ne[0] == 1 && weights->ne[1] == 8 && weights->ne[2] == experts->ne[2] && weights->ne[3] == 1 &&
        (!expert_scale || ggml_are_same_shape(expert_scale, weights)) &&
        dst->ne[0] == 2048 && dst->ne[1] == experts->ne[2] && dst->ne[2] == 1 && dst->ne[3] == 1;
}
