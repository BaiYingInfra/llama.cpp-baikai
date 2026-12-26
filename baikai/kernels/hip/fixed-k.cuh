#pragma once

#include "../../runtime/hip-switches.h"
#include "../../models/gfx1151.h"
#include "expert-tile.h"

#include <type_traits>

// Single-sequence gfx1151 prefill. All K blocks belong to one workgroup.
// Dense tiles visit output rows first. Expert tiles skip empty ranges before using LDS.
template <ggml_type type, int J, int K, bool expert>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8), 2)
static __global__ void mul_mat_q_fixed_k(const char * x, const int * y, const int * ids, const int * bounds,
                                        float * dst, int rows, int cols, int ncols_y) {
#if defined(__gfx1151__)
    constexpr int I = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8);
    constexpr int stride = K / ggml_cuda_type_traits<type>::qk;
    constexpr bool striped = expert && type == GGML_TYPE_Q5_K;
    const int e = blockIdx.z;
    const int row = (expert && !striped ? blockIdx.y : blockIdx.x) * I;
    const int begin = expert ? bounds[e] : 0;
    const int count = expert ? bounds[e + 1] - begin : cols;
    const int x_offset = (e * rows + row) * stride;
    const int first_tile = expert && !striped ? blockIdx.x : blockIdx.y;
    // Two column stripes per expert keep adjacent workgroups on adjacent weight rows.
    // A hot expert can have more than two tiles. Its workgroups continue in steps of two.
    for (int col = first_tile * J; col < count; col += gridDim.y * J) {
        extern __shared__ int indices[];
        const int lane = threadIdx.y * 32 + threadIdx.x;
        if (lane < J) {
            indices[lane] = expert ? baikai::expert_index(ids, begin, count, col + lane) : lane;
        }
        __syncthreads();

        const int y_offset = (begin + col) * (sizeof(block_q8_1_mmq) / sizeof(int));
        const int out_offset = (expert ? 0 : col * rows) + row;
        // ncols_y is the stride across all packed slots, not the current expert's count.
        mul_mat_q_process_tile<type, J, false, false, GGML_PREC_Q8, false>(
            x, nullptr, x_offset, y + y_offset, indices, dst, out_offset, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
            stride, ncols_y, rows, rows - row - 1, min(J, count - col), 0, stride, GGML_TYPE_F32);
        if constexpr (!striped) {
            return;
        }
        __syncthreads(); // All waves must finish reading indices before the next tile.
    }
#else
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static bool baikai_launch_fixed_mmq(const mmq_args & args, cudaStream_t stream, int cc,
                                    int nti, dim3 block_dims, int nbytes_shared) {
    if constexpr (!has_fusion && !fallback && prec_src1 == GGML_PREC_Q8 &&
                  ((type == GGML_TYPE_Q8_0 && (J == 80 || J == 128)) || (type == GGML_TYPE_Q4_K && J == 64) ||
                   (type == GGML_TYPE_Q5_K && (J == 32 || J == 64)))) {
        constexpr bool expert = type != GGML_TYPE_Q8_0;
        const bool supported_shape = expert
            ? baikai::expert_shape(args.ncols_x, args.nrows_x, type == GGML_TYPE_Q4_K)
            : baikai::dense_shape(args.ncols_x, args.nrows_x);
        constexpr int min_tokens = ((type == GGML_TYPE_Q8_0 && J == 80) || (type == GGML_TYPE_Q5_K && J == 32)) ? 512 : 1025;
        const int tokens = expert ? args.ncols_dst / 8 : args.ncols_dst;
        if (baikai::use_fixed_mmq() && cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 && supported_shape &&
            args.type_dst == GGML_TYPE_F32 && !args.fusion.x_scale && !args.fusion.gate_scale &&
            (!expert || args.expert_bounds) && tokens >= min_tokens && tokens <= 2048 &&
            args.nsamples_x == 1 && args.nsamples_y == 1 && args.nchannels_x == (expert ? 256 : 1) &&
            args.nchannels_y == 1 && (args.ids_dst != nullptr) == expert &&
            args.ncols_dst == tokens * (expert ? 8 : 1) && args.ncols_y == args.ncols_dst &&
            args.stride_row_x == args.ncols_x / ggml_cuda_type_traits<type>::qk && args.nrows_dst == args.nrows_x &&
            (!expert || args.stride_channel_x == args.nrows_x * args.stride_row_x)) {
            const dim3 grid = type == GGML_TYPE_Q5_K ? dim3(nti, 2, 256) :
                              expert ? dim3((tokens + J - 1)/J, nti, 256) : dim3(nti, args.ntj, 1);
            auto launch = [&](auto k) {
                mul_mat_q_fixed_k<type, J, decltype(k)::value, expert><<<grid, block_dims, nbytes_shared, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, static_cast<float *>(args.dst), args.nrows_x, args.ncols_dst, args.ncols_y);
            };
            if (args.ncols_x == 512) {
                launch(std::integral_constant<int, 512>{});
            } else if (args.ncols_x == 2048) {
                launch(std::integral_constant<int, 2048>{});
            } else {
                launch(std::integral_constant<int, 4096>{});
            }
            return true;
        }
    }
    return false;
}
