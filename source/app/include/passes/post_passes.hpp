/*
 * Horizon-based ambient occlusion (HBAO; Bavoil et al., 2008) and the post-process pass:
 * screen-space reflections, tone mapping and FXAA (Lottes, 2009).
 */
#pragma once

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class HbaoPass final : public PassBase<HbaoPass>
    {
        friend class PassBase<HbaoPass>;

    public:
        struct Settings
        {
            float    radius {80.0f};
            float    bias {0.2f};
            float    intensity {4.0f};
            uint32_t maxRadiusPixels {256};
            uint32_t stepCount {4};
            uint32_t directionCount {4};
        };

        HbaoPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders} {}

        [[nodiscard]] FrameGraphResource addPass(FrameGraph&,
                                                 FrameGraphResource cameraBlock,
                                                 FrameGraphResource depth,
                                                 FrameGraphResource normal,
                                                 vrf::Extent2D      extent,
                                                 const Settings&);

    private:
        struct PipelineDesc
        {};
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc&) { return 0; }

        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;
        const ShaderCache&                  m_Shaders;
    };

    class PostProcessPass final : public PassBase<PostProcessPass>
    {
        friend class PassBase<PostProcessPass>;

    public:
        struct Settings
        {
            bool ssr {false};
            bool toneMapping {false};
            // Ordinal of ToneMapOperator (render_settings.hpp), passed as a push constant.
            uint32_t toneMapOperator {0};
            bool     fxaa {false};
            float    reflectionFactor {1.0f};
            uint32_t maxSteps {32};
            uint32_t binaryRefinement {6};
            float    stride {0.1f};
            float    thickness {1.0f};
        };

        PostProcessPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders}
        {}

        [[nodiscard]] FrameGraphResource addPass(FrameGraph&,
                                                 FrameGraphResource cameraBlock,
                                                 FrameGraphResource color,
                                                 FrameGraphResource depth,
                                                 FrameGraphResource normal,
                                                 FrameGraphResource metallicRoughnessAO,
                                                 vrf::Extent2D      extent,
                                                 const Settings&);

    private:
        // Keyword fields only; the SSR parameters are push constants.
        struct PipelineDesc
        {
            bool ssr {false};
            bool toneMapping {true};
            bool fxaa {false};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, d.ssr);
            hashCombine(h, d.toneMapping);
            hashCombine(h, d.fxaa);
            return h;
        }
        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;
        const ShaderCache&                  m_Shaders;
    };
} // namespace pvw
