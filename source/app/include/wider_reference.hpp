/*
 * Source widening (Sec. V-A; the parameter s of Eq. (6) and Table I): the source frustum is
 * widened toward the target view.
 *
 * A lateral warp leaves a band along one image edge that the source frustum does not cover. The
 * band is caused by frustum truncation, not by occlusion, but it appears as holes all the same.
 * Widening the source toward the target removes it.
 *
 * Geometry: the target view lies `displacement` meters to one side, so at depth z its frustum
 * edge is displacement / z further out in tangent space. The offset is largest at the near plane,
 * hence the margin displacement / zNear. At scale 1 the widened edge covers the target's edge at
 * every depth. The image width grows by the same tangent ratio, which keeps the angular density
 * of the native render.
 *
 * Only the source view changes. The target grid, the warp output, the inpainting, the hole mask
 * and the metrics keep the native FoV and extent. displayCrop is the native window inside the
 * wide image, a whole number of pixels at equal density.
 */
#pragma once

#include <cmath>
#include <cstdint>

#include <vrf/core/math.hpp>

#include "camera_projection.hpp"
#include "upload_blocks.hpp" // CameraInfo

namespace pvw
{
    // Lateral warping has one target view, so one side is widened. Center warping synthesizes
    // both eyes from a center view and widens both sides, each by half the baseline.
    enum class WidenSide
    {
        Right,
        Left,
        Both
    };

    struct WiderReference
    {
        CameraInfo    camera;
        vrf::Extent2D extent;
        glm::vec4     displayCrop {0.0f, 0.0f, 1.0f, 1.0f}; // native FoV in the wide image
    };

    // `displacement` is the distance from the source view to the target view: the full baseline
    // for lateral warping, half of it for each eye in center warping. `scale` is s.
    inline WiderReference buildWiderReference(const CameraInfo&      camera,
                                              const vrf::Extent2D    extent,
                                              const FrustumTangents& base,
                                              const float            displacement,
                                              const float            scale,
                                              const WidenSide        side)
    {
        const float tanWidth = base.right - base.left;
        const float margin   = std::abs(displacement) / camera.zNear * scale; // per widened side
        const float sides    = side == WidenSide::Both ? 2.0f : 1.0f;

        // The margin is rounded up to a whole number of columns at native density and the
        // frustum is derived from that integer width. The native window then lies on the texel
        // grid and the crop blit copies it without resampling.
        uint32_t wideWidth = std::max(
            static_cast<uint32_t>(std::ceil(static_cast<float>(extent.width) * (tanWidth + sides * margin) / tanWidth)),
            extent.width);
        // Centered window: the growth must be even, or the native window starts on a half column.
        if (side == WidenSide::Both && ((wideWidth - extent.width) & 1u) != 0u)
            ++wideWidth;

        const float tanWideWidth = tanWidth * static_cast<float>(wideWidth) / static_cast<float>(extent.width);
        const float grow         = tanWideWidth - tanWidth; // total tangent added across both edges
        const float addL         = side == WidenSide::Left ? grow : (side == WidenSide::Both ? grow * 0.5f : 0.0f);
        const float addR         = side == WidenSide::Right ? grow : (side == WidenSide::Both ? grow * 0.5f : 0.0f);

        WiderReference        out;
        const FrustumTangents wide {base.left - addL, base.right + addR, base.up, base.down};
        out.camera            = camera;
        out.camera.projection = wide.projection(camera.zNear, camera.zFar);
        out.extent            = {wideWidth, extent.height};
        const float cropW     = static_cast<float>(extent.width) / static_cast<float>(wideWidth);
        const float cropX     = side == WidenSide::Left ? 1.0f - cropW :
                                side == WidenSide::Both ? (1.0f - cropW) * 0.5f :
                                                          0.0f;
        out.displayCrop       = {cropX, 0.0f, cropW, 1.0f};
        return out;
    }
} // namespace pvw
