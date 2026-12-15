/*
 * Adaptive grid of the mesh warping baseline: selects the quadtree cells that GraphicsWarpPass
 * draws instead of the regular grid. A cell of up to `maxCell` x `maxCell` source pixels (a power
 * of two, at most 16) is kept whole where one of two criteria allows it, and is divided down to
 * one pixel elsewhere:
 *   - depth range, after Didyk et al., "Adaptive image-space stereo view synthesis", Vision,
 *     Modeling, and Visualization, 2010: the depth range of the cell moves its content by at most
 *     `tolerance` target pixels relative to each other;
 *   - collinearity, after the partial cross-kernel surface reduction of Schollmeyer et al.,
 *     "Efficient hybrid image warping for high frame-rate stereoscopic rendering", IEEE TVCG
 *     23(4), 2017: the pixels of the cell form a connected, nearly planar surface, so that a
 *     slanted surface is not divided only because its depth range is large.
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
                                               float              tolerance,
                                               bool               collinear);

    private:
        struct PipelineDesc
        {
            uint32_t stage; // 0 init, 1 reduce, 2 select
            bool     collinear;
        };
        friend std::size_t hashValue(const PipelineDesc& d) { return d.stage * 2u + (d.collinear ? 1u : 0u); }
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
