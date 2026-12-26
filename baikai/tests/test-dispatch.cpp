#include "../models/gfx1151.h"
#include "../kernels/hip/expert-tile.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    using namespace baikai;

    // Exercise every prefix/tail, including the Windows-only lower limits.
    for (int n = 0; n <= 4097; ++n) {
        const bool windows = n >= 33 && n <= 1024;
        const bool short_linux = n >= 33 && n <= 2048;
        const bool long_linux = n >= 33 && n <= 4096;
        REQUIRE(concat_shape(n, 8192, false) == windows);
        REQUIRE(!concat_shape(n, 10240, false));
        REQUIRE(concat_shape(n, 8192, true) == long_linux);
        REQUIRE(concat_shape(n, 10240, true) == long_linux);
        REQUIRE(!concat_shape(n, 8191, true));
        REQUIRE(reduction_shape(n, 2048, 8, false) == windows);
        REQUIRE(reduction_shape(n, 2048, 8, true) == short_linux);
        REQUIRE(!reduction_shape(n, 2048, 7, true));
        REQUIRE(!reduction_shape(n, 4096, 8, true));
        REQUIRE(group_top8(true, 256, 8, n, false) == short_linux);
        REQUIRE(!group_top8(false, 256, 8, n, false));
        REQUIRE(!group_top8(true, 256, 8, n, true));
        REQUIRE(!group_top8(true, 255, 8, n, false));
        REQUIRE(!group_top8(true, 256, 9, n, false));

        const bool prefill = n >= 512 && n <= 2048;
        REQUIRE(preferred_tile(true, false, n) == (prefill ? 80 : 0));
        REQUIRE(preferred_tile(false, true, n) == (prefill ? (n <= 1024 ? 32 : 64) : 0));
        REQUIRE(preferred_tile(false, false, n) == 0);
    }

    for (int n : {512, 4096, 8192}) {
        REQUIRE(dense_shape(2048, n));
        REQUIRE(dense_shape(n, 2048) == (n != 8192));
    }
    REQUIRE(!dense_shape(2048, 2048));
    REQUIRE(expert_shape(2048, 512, true));
    REQUIRE(!expert_shape(2048, 512, false));
    REQUIRE(expert_shape(512, 2048, false));
    REQUIRE(!expert_shape(512, 2048, true));

    // No padding may be read for empty experts or the final partial tile.
    static_assert(expert_index(nullptr, 0, 0, 0) == 0);
    std::array<int, 2048> slots{};
    for (int i = 0; i < 2048; ++i) {
        slots[i] = i + 1;
    }
    for (int width : {32, 64}) {
        for (int count = 0; count <= 2048; ++count) {
            for (int begin : {0, 2048 - count}) {
                int visited = 0;
                for (int stripe = 0; stripe < 2; ++stripe) {
                    for (int col = stripe * width; col < count; col += 2 * width) {
                        for (int lane = 0; lane < width; ++lane) {
                            const int idx = expert_index(slots.data(), begin, count, col + lane);
                            REQUIRE(idx == (col + lane < count ? begin + col + lane + 1 : 0));
                            visited += idx != 0;
                        }
                    }
                }
                REQUIRE(visited == count);
            }
        }
    }

    ggml_tensor order{};
    order.op = GGML_OP_ARGSORT;
    order.type = GGML_TYPE_I32;
    order.ne[0] = 256;
    order.nb[1] = order.ne[0] * sizeof(int32_t);
    ggml_tensor ids{};
    ids.type = GGML_TYPE_I32;
    ids.op = GGML_OP_VIEW;
    ids.ne[0] = 8;
    ids.nb[0] = sizeof(int32_t);
    ids.nb[1] = order.nb[1];
    REQUIRE(!ranked_ids(nullptr, 256));
    REQUIRE(!ranked_ids(&ids, 256));
    ids.src[0] = &order;
    REQUIRE(ranked_ids(&ids, 256));
    REQUIRE(!ranked_ids(&ids, 128));
    for (int bit = 0; bit < 5; ++bit) {
        auto bad = ids;
        switch (bit) {
            case 0: bad.view_offs = sizeof(int32_t); break;
            case 1: bad.nb[0] *= 2; break;
            case 2: bad.nb[1] /= 2; break;
            case 3: bad.type = GGML_TYPE_F32; break;
            case 4: bad.op = GGML_OP_NONE; break;
        }
        REQUIRE(!ranked_ids(&bad, 256));
    }
    // A regular external list may contain skipped (-1) slots.
    order.op = GGML_OP_NONE;
    REQUIRE(!ranked_ids(&ids, 256));
    return 0;
}
