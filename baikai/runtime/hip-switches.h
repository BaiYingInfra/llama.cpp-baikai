#pragma once

#include <cstdlib>
#include <cstring>

namespace baikai {

#ifdef __linux__
constexpr bool linux_hip = true;
#else
constexpr bool linux_hip = false;
#endif

inline bool read_switch(const char * name) {
    const char * value = std::getenv(name);
    if (value == nullptr) {
        return linux_hip;
    }
    if (std::strcmp(value, "0") == 0) {
        return false;
    }
    if (std::strcmp(value, "1") == 0) {
        return true;
    }
    GGML_ABORT("%s must be 0 or 1", name);
}

inline bool use_fixed_mmq() {
    static const bool enabled = read_switch("BAIKAI_MMQ");
    return enabled;
}

} // namespace baikai
