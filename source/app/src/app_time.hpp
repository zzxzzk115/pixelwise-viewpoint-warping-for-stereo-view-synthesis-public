// Monotonic clock reading shared by the application's source files.
#pragma once

#include <chrono>

namespace pvw
{
    [[nodiscard]] inline double nowSeconds()
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
} // namespace pvw
