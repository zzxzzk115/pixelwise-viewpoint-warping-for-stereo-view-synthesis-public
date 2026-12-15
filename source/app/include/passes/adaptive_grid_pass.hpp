/*
 * Adaptive grid of the mesh warping baseline: selects the quadtree cells that GraphicsWarpPass
 * draws instead of the regular grid, after the adaptive subdivision of Didyk et al., "Adaptive
 * image-space stereo view synthesis", Vision, Modeling, and Visualization, 2010. A cell of up to
 * `maxCell` x `maxCell` source pixels (a power of two, at most 16) is kept whole where the source
 * depth moves its content by at most `tolerance` target pixels relative to each other; elsewhere
 * it is divided down to one pixel.
 */
#pragma once

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    struct AdaptiveGridData
    {
        // Draw arguments (a VriDrawDesc) followed by one packed cell per instance.
        FrameGraphResource cells {-1};
        // Quadtree level of every one-pixel cell, (width - 1) x (height - 1) entries.
        FrameGraphResource levels {-1};
    };

    class AdaptiveGridPass final : public PassBase<AdaptiveGridPass>
    {
        friend class PassBase<AdaptiveGridPass>;

    public:
        AdaptiveGridPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders}
        {}

        // Expects the warp matrices on the blackboard (uploadWarpBlock).
        [[nodiscard]] AdaptiveGridData addPass(FrameGraph&,
                                               FrameGraphBlackboard&,
                                               FrameGraphResource depth,
                                               vrf::Extent2D      targetExtent,
                                               uint32_t           maxCell,
                                               float              tolerance);

    private:
        struct PipelineDesc
        {
            uint32_t stage; // 0 init, 1 reduce, 2 select
        };
        friend std::size_t                               hashValue(const PipelineDesc& d) { return d.stage; }
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
