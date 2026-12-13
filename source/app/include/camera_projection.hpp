/*
 * View frustum described by tangents.
 *
 * A frustum built from fovY and aspect is symmetric. A headset's per-eye frustum is not: the
 * nasal side is narrower than the temporal side. --headset-profile supplies measured tangents, so
 * the desktop and benchmark modes render with a headset's frustum.
 */
#pragma once

#include "vrf/core/math.hpp"

namespace pvw
{
    // Tangent half-extents of one eye's frustum, signed like XrFovf: left/down negative,
    // right/up positive.
    struct FrustumTangents
    {
        float left {0.0f};
        float right {0.0f};
        float up {0.0f};
        float down {0.0f};

        [[nodiscard]] static FrustumTangents Symmetric(float fovYDeg, float aspect);

        [[nodiscard]] glm::mat4 projection(float zNear, float zFar) const;

        // Vertical angle of the equivalent symmetric frustum, for CameraInfo::fovY. It does not
        // round-trip an asymmetric frustum.
        [[nodiscard]] float fovYDegrees() const;

        // Width over height in tangent space. Pixels are square only when this equals the
        // render extent's aspect.
        [[nodiscard]] float tangentAspect() const;
    };

    struct StereoTangents
    {
        FrustumTangents eye[2]; // [0] = left
    };

    // Logs once (guarded by `warned`) when the frustum's tangent aspect differs from the render
    // extent's aspect, in which case pixels are not square. Not an error.
    void warnProjectionAspect(const FrustumTangents&, vrf::Extent2D renderExtent, bool& warned);
} // namespace pvw
