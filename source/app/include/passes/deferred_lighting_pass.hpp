// Fullscreen deferred shading of the G-buffer into an HDR color target: one shadowed directional
// light, point lights, LTC area lights (Heitz et al., 2016), ambient occlusion and an optional
// environment.
#pragma once

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "shader_cache.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    class DeferredLightingPass final : public PassBase<DeferredLightingPass>
    {
        friend class PassBase<DeferredLightingPass>;

    public:
        DeferredLightingPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        // Reads GBufferData, CameraData and LightData from the blackboard and fills
        // SceneColorData.hdr. The enable flags select the matching shader variant.
        void addPass(FrameGraph&,
                     FrameGraphBlackboard&,
                     FrameGraphResource shadowMap,
                     FrameGraphResource hbao,
                     bool               enableHbao,
                     FrameGraphResource ltcMatrix,
                     FrameGraphResource ltcMagnitude,
                     bool               enableLtc,
                     FrameGraphResource envMap,
                     bool               enableEnvMap,
                     vrf::Extent2D      extent);

    private:
        struct PipelineDesc
        {
            bool enableHbao {true};
            bool enableLtc {false};
            bool enableEnvMap {false};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, d.enableHbao);
            hashCombine(h, d.enableLtc);
            hashCombine(h, d.enableEnvMap);
            return h;
        }

        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
