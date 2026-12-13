// Deferred lighting of the reference view. One fullscreen pass reads the G-buffer, the shadow
// map and, when enabled, HBAO, the LTC lookup tables and the environment map, and writes HDR
// scene colour (RGBA16F). Area lights use linearly transformed cosines (Heitz et al.,
// "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines", 2016).

#include "passes/deferred_lighting_pass.hpp"
#include "passes/pass_profiling.hpp"

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>

#include "passes/shader_layout.hpp"

namespace pvw
{
    namespace
    {
        constexpr VriFormat kHdrFormat = VriFormat_RGBA16_SFLOAT;

        struct LightingOutputs
        {
            FrameGraphResource hdr;
        };
    } // namespace

    void DeferredLightingPass::addPass(FrameGraph&              fg,
                                       FrameGraphBlackboard&    blackboard,
                                       const FrameGraphResource shadowMap,
                                       const FrameGraphResource hbao,
                                       const bool               enableHbao,
                                       const FrameGraphResource ltcMatrix,
                                       const FrameGraphResource ltcMagnitude,
                                       const bool               enableLtc,
                                       const FrameGraphResource envMap,
                                       const bool               enableEnvMap,
                                       const vrf::Extent2D      extent)
    {
        const auto& gbuffer     = blackboard.get<GBufferData>();
        const auto  cameraBlock = blackboard.get<CameraData>().cameraBlock;
        const auto  lightBlock  = blackboard.get<LightData>().lightBlock;

        // The HBAO, LTC and environment-map bindings exist only in the variants whose keyword
        // enables them, so names are looked up in the same variant the pipeline uses.
        const auto fs = m_Shaders.resolve("reference/deferred_lighting",
                                          vrf::ShaderStage::Fragment,
                                          {{"ENABLE_HBAO", enableHbao ? 1u : 0u},
                                           {"ENABLE_LTC", enableLtc ? 1u : 0u},
                                           {"ENABLE_ENV_MAP", enableEnvMap ? 1u : 0u}});
        if (!fs)
        {
            vrf::LogError("DeferredLightingPass: {}", fs.error().message);
            return;
        }

        const auto& outputs = addProfiledPass<LightingOutputs>(
            fg,
            "DeferredLightingPass",
            [&](FrameGraph::Builder& builder, LightingOutputs& data) {
                builder.read(cameraBlock, shaderVar(*fs, "u_Camera"));
                builder.read(lightBlock, shaderVar(*fs, "u_LightBlock"));

                const auto readGBuffer =
                    [&](FrameGraphResource resource, const char* name, const vrf::fg::ImageAspect aspect) {
                        builder.read(resource,
                                     vrf::fg::TextureRead {
                                         .binding     = shaderVar(*fs, name),
                                         .type        = vrf::fg::TextureRead::Type::SampledImage,
                                         .imageAspect = aspect,
                                     });
                    };
                readGBuffer(gbuffer.albedo, "t_GAlbedo", vrf::fg::ImageAspect::Color);
                readGBuffer(gbuffer.normal, "t_GNormal", vrf::fg::ImageAspect::Color);
                readGBuffer(gbuffer.emissive, "t_GEmissive", vrf::fg::ImageAspect::Color);
                readGBuffer(gbuffer.metallicRoughnessAO, "t_GMetallicRoughnessAO", vrf::fg::ImageAspect::Color);
                readGBuffer(gbuffer.depth, "t_GDepth", vrf::fg::ImageAspect::Depth);
                readGBuffer(shadowMap, "t_ShadowMap", vrf::fg::ImageAspect::Depth);
                if (enableHbao)
                    readGBuffer(hbao, "t_HBAO", vrf::fg::ImageAspect::Color);
                readGBuffer(gbuffer.coatSpec, "t_GCoatSpec", vrf::fg::ImageAspect::Color);
                if (enableLtc)
                {
                    readGBuffer(ltcMatrix, "t_LtcMatrix", vrf::fg::ImageAspect::Color);
                    readGBuffer(ltcMagnitude, "t_LtcMagnitude", vrf::fg::ImageAspect::Color);
                }
                if (enableEnvMap)
                    readGBuffer(envMap, "t_EnvMap", vrf::fg::ImageAspect::Color);

                data.hdr = builder.create<vrf::fg::FrameGraphTexture>(
                    "SceneColorHDR",
                    {.extent = extent,
                     .format = kHdrFormat,
                     .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                data.hdr = builder.write(data.hdr,
                                         vrf::fg::Attachment {
                                             .index       = 0,
                                             .imageAspect = vrf::fg::ImageAspect::Color,
                                             .clearValue  = vrf::fg::ClearValue::OpaqueBlack,
                                         });
            },
            [this,
             enableHbao,
             enableLtc,
             enableEnvMap,
             linear = shaderVar(*fs, "s_Linear").location,
             shadow = shaderVar(*fs, "s_Shadow").location,
             env =
                 enableEnvMap ? shaderVar(*fs, "s_EnvMap").location : decltype(shaderVar(*fs, "s_Linear").location) {}](
                const LightingOutputs&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                rc.SetSampler(linear.set, linear.binding, rc.samplers["linearClamp"]);
                rc.SetSampler(shadow.set, shadow.binding, rc.samplers["shadowCompare"]);
                if (enableEnvMap)
                    rc.SetSampler(env.set, env.binding, rc.samplers["anisotropicRepeat"]);
                rc.RenderFullScreenPostProcess(getPipeline(PipelineDesc {enableHbao, enableLtc, enableEnvMap}));
            });
        blackboard.add<SceneColorData>().hdr = outputs.hdr;
    }

    vrf::fg::PassPipeline DeferredLightingPass::createPipeline(const PipelineDesc& desc) const
    {
        const bool                            enableHbao   = desc.enableHbao;
        const bool                            enableLtc    = desc.enableLtc;
        const bool                            enableEnvMap = desc.enableEnvMap;
        const std::vector<vrf::ShaderKeyword> keywords {
            {"ENABLE_HBAO", enableHbao ? 1u : 0u},
            {"ENABLE_LTC", enableLtc ? 1u : 0u},
            {"ENABLE_ENV_MAP", enableEnvMap ? 1u : 0u},
        };

        auto vs = m_Shaders.resolve("reference/deferred_lighting", vrf::ShaderStage::Vertex, keywords);
        auto fs = m_Shaders.resolve("reference/deferred_lighting", vrf::ShaderStage::Fragment, keywords);
        if (!vs || !fs)
        {
            vrf::LogError("DeferredLightingPass: shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        // The shadow map and its comparison sampler (set 1, bindings 5 and 11) are flagged for
        // comparison sampling.
        auto layoutInfo =
            buildLayoutFromReflection(m_Device,
                                      "DeferredLightingPass",
                                      {&*vs, &*fs},
                                      VriShaderStage_Vertex | VriShaderStage_Fragment,
                                      0,
                                      {{.set = 1, .binding = 5, .flags = VriDescriptorRange_Comparison},
                                       {.set = 1, .binding = 11, .flags = VriDescriptorRange_Comparison}});
        if (!layoutInfo)
            return {};

        auto pipeline = vrf::GraphicsPipelineBuilder {}
                            .SetPipelineLayout(layoutInfo->handle)
                            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                            .SetTopology(VriPrimitiveTopology_TriangleList)
                            .SetCullMode(VriCullMode_None)
                            .AddColorAttachment(kHdrFormat)
                            .Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("DeferredLightingPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false};
    }
} // namespace pvw
