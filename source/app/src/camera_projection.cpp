// Frustum tangents: projection matrix, derived angles and the aspect check for a fixed
// headset projection.
#include "camera_projection.hpp"

#include <cmath>

#include "vrf/core/log.hpp"

namespace pvw
{
    void warnProjectionAspect(const FrustumTangents& frustum, const vrf::Extent2D renderExtent, bool& warned)
    {
        if (warned || renderExtent.width == 0 || renderExtent.height == 0)
            return;
        const float pixelAspect = static_cast<float>(renderExtent.width) / static_cast<float>(renderExtent.height);
        const float tangent     = frustum.tangentAspect();
        // A difference below 1 % is attributed to rounding of the extent.
        if (std::abs(tangent - pixelAspect) <= 0.01f * pixelAspect)
            return;
        warned = true;
        vrf::LogWarning("pvw: frustum tangent aspect {:.4f} vs render extent {}x{} aspect {:.4f} "
                        "({:+.1f} %): pixels are not square, "
                        "so one pixel subtends a different angle horizontally and vertically.",
                        tangent,
                        renderExtent.width,
                        renderExtent.height,
                        pixelAspect,
                        100.0f * (tangent / pixelAspect - 1.0f));
    }

    FrustumTangents FrustumTangents::Symmetric(const float fovYDeg, const float aspect)
    {
        const float tanHalfY = std::tan(glm::radians(fovYDeg) * 0.5f);
        const float tanHalfX = tanHalfY * aspect;
        return {-tanHalfX, tanHalfX, tanHalfY, -tanHalfY};
    }

    glm::mat4 FrustumTangents::projection(const float zNear, const float zFar) const
    {
        // With GLM_FORCE_DEPTH_ZERO_TO_ONE, glm::frustum builds the off-axis projection with
        // depth in [0, 1], the same form vrf::xr::ProjectionFromFov produces for an OpenXR eye.
        return glm::frustum(left * zNear, right * zNear, down * zNear, up * zNear, zNear, zFar);
    }

    float FrustumTangents::fovYDegrees() const { return glm::degrees(std::atan(up) - std::atan(down)); }

    float FrustumTangents::tangentAspect() const { return (right - left) / (up - down); }
} // namespace pvw
