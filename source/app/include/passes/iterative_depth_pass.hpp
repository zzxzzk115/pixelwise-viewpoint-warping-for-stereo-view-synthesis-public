#pragma once

#include "passes/compute_warp_passes.hpp"

namespace pvw
{
    // Single-layer iterative depth warping baseline (supplement Sec. 4): fixed-point inversion
    // after Bowles et al., "Iterative image warping", 2012, with the bounded search of Lee et
    // al., "Iterative depth warping", ACM TOG 2018, restricted to axis-aligned bounds and one
    // depth layer. Produces the depth payload only; depth filling and color reconstruction are
    // shared with ComputeWarp.
    class IterativeDepthPass final : public PassBase<IterativeDepthPass>
    {
        friend class PassBase<IterativeDepthPass>;

    public:
        IterativeDepthPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}
        [[nodiscard]] ForwardWarpData addPass(FrameGraph&,
                                              FrameGraphBlackboard&,
                                              FrameGraphResource depth,
                                              vrf::Extent2D,
                                              uint32_t seeds,
                                              uint32_t iterations);

    private:
        struct PipelineDesc
        {
            uint32_t stage;
        };
        friend std::size_t                               hashValue(const PipelineDesc& d) { return d.stage; }
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;
        const ShaderCache&                               m_Shaders;
    };
} // namespace pvw
