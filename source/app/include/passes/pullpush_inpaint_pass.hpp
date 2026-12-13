/*
 * Depth-aware pull-push inpainting (Sec. V-D, supplementary Alg. 4), built on the pull-push
 * algorithm of Gortler et al., "The Lumigraph", SIGGRAPH 1996, Sec. 3.5.
 *
 * The alpha channel encodes validity and depth, so the fill rejects samples from another
 * surface.
 */
#pragma once

#include <vector>

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class PullPushInpaintPass final : public PassBase<PullPushInpaintPass>
    {
        friend class PassBase<PullPushInpaintPass>;

    public:
        PullPushInpaintPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        struct Settings
        {
            bool     useComputeWarping {true}; // input alpha follows the compute warp's convention
            bool     scanlineFill {false};     // holes carry depth guides from depth filling
            bool     depthAware {true};
            float    depthThreshold {0.01f}; // tolerance at the finest level; doubles per level
            uint32_t gridSize {2};           // 2, 4 or 8: width of the coarsening kernel
            uint32_t maxLevels {0};          // 0 = full pyramid
            uint32_t skyMode {0};            // 0 mixed, 1 sky guides only, 2 finite/unknown holes only
        };

        // Returns the filled image at full resolution.
        [[nodiscard]] FrameGraphResource addPass(FrameGraph&, FrameGraphResource input, const Settings&);

    private:
        // computeFinest selects the in-place compute refinement of level 0. Tolerances and
        // maxLevels are push constants and not part of the key.
        struct PipelineDesc
        {
            bool      push {false};
            bool      computeFinest {false};
            VriFormat format {VriFormat_Unknown};
            bool      depthAware {true};
            bool      useComputeWarping {true};
            bool      scanlineFill {false};
            uint32_t  gridSize {2};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, d.push);
            hashCombine(h, d.computeFinest);
            hashCombine(h, static_cast<uint32_t>(d.format));
            hashCombine(h, d.depthAware);
            hashCombine(h, d.useComputeWarping);
            hashCombine(h, d.scanlineFill);
            // gridSize is a keyword of the pull (coarsening) pipeline only.
            hashCombine(h, d.push ? 0u : d.gridSize);
            return h;
        }

        // addPass and createPipeline both map settings to keywords through these functions, so
        // they resolve the same shader variant.
        [[nodiscard]] static PipelineDesc descFor(const Settings&, bool push, bool computeFinest, VriFormat format);
        [[nodiscard]] static std::vector<vrf::ShaderKeyword> keywordsFor(const PipelineDesc&);
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader>     resolveShader(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline                  createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
