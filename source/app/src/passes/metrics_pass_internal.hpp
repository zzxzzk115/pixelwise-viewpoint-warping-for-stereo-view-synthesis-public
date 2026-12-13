// Constants and push-constant blocks shared by the source files of MetricsPass: the work-group
// size of the metric shaders, the layout of the accumulator, and one constants struct per shader.
#pragma once

#include <cstdint>

#include <glm/glm.hpp>

namespace pvw
{
    inline constexpr uint32_t kGroupSizeX = 16;
    inline constexpr uint32_t kGroupSizeY = 16;

    struct MetricsConstants
    {
        glm::ivec2 texSize;
        int32_t    groupsX;
        int32_t    numGroups;
    };

    struct ReduceConstants
    {
        int32_t count;
        int32_t outX;
        int32_t offset;
        int32_t accumulate;
    };

    struct FlickerConstants
    {
        glm::ivec2 texSize;
        int32_t    groupsX;
        int32_t    numGroups;
        int32_t    historyValid;
        int32_t    pad0;
    };

    // Accumulator slots, one texel each: 0/1 squared error and SSIM, 2/3 FLIP, 4/5 temporal
    // change. The first slot of a pair is the full frame, the second the hole mask. Components:
    // x = sum of the metric, y = SSIM sum, z = SSIM sample count, w = pixel count.
    inline constexpr uint32_t kAccumSlots      = 6;
    inline constexpr int32_t  kSlotFlickerHole = 5;

    struct FlipConstants
    {
        glm::ivec2 texSize;
        float      ppd;
        int32_t    spatialRadius;
        int32_t    featureRadius;
        int32_t    groupsX;
        int32_t    numGroups;
        int32_t    pad1;
    };
} // namespace pvw
