#pragma once

namespace baikai {

// Use the expert's own count, even when adjacent experts share a padded allocation.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr int expert_index(const int * ids, int begin, int count, int column) {
    return column < count ? ids[begin + column] : 0;
}

} // namespace baikai
