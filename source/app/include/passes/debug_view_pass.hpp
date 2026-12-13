/*
 * Converts pipeline intermediates (warped color, depth payload, hole mask) into displayable
 * images.
 */
#pragma once

#include <cstdint>
#include <vector>

#include <fg/Fwd.hpp>
#include <vrf/fg/resource_access.hpp>

#include "pass_base.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class DebugViewPass final : public PassBase<DebugViewPass>
    {
        friend class PassBase<DebugViewPass>;

    public:
        DebugViewPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders} {}

        // Linear color to sRGB RGBA8.
        [[nodiscard]] FrameGraphResource addPass(FrameGraph&, FrameGraphResource source, vrf::Extent2D extent);
        // The depth payload as a grayscale image with the disocclusions marked.
        [[nodiscard]] FrameGraphResource addFigureDepthPass(FrameGraph&,
                                                            FrameGraphResource depth,
                                                            FrameGraphResource holeMask,
                                                            vrf::Extent2D      extent,
                                                            float              zNear,
                                                            float              zFar);
        // `color` with the disocclusions marked, in the format of `color`.
        [[nodiscard]] FrameGraphResource
        addHoleOverlayPass(FrameGraph&, FrameGraphResource color, FrameGraphResource holeMask, vrf::Extent2D extent);

    private:
        struct PipelineDesc
        {
            bool      figureDepth {false};
            bool      holeOverlay {false};
            VriFormat overlayFormat {VriFormat_Unknown};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, d.figureDepth);
            hashCombine(h, d.holeOverlay);
            hashCombine(h, static_cast<uint32_t>(d.overlayFormat));
            return h;
        }

        [[nodiscard]] static const char*                 shaderIdFor(const PipelineDesc&);
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveFragment(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
