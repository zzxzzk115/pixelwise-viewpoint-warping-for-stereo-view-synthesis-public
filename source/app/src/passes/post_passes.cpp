// Screen-space passes of the reference view.
//
// HbaoPass: horizon-based ambient occlusion (Bavoil et al., "Image-Space Horizon-Based Ambient
// Occlusion", 2008), written to an R8 target that deferred lighting reads.
// PostProcessPass: one fullscreen pass with screen-space reflections (McGuire and Mara,
// "Efficient GPU Screen-Space Ray Tracing", 2014), tone mapping and FXAA (Lottes, 2009), each
// enabled by a shader keyword. The output stays RGBA16F.

#include "passes/post_passes.hpp"
#include "passes/pass_profiling.hpp"

#include <algorithm>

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

        // Push constants of the post pass. Mirrors PostSettings in post/post_process.slang field
        // for field. The pipeline layout takes its size from this struct.
        struct PostPushConstants
        {
            float    reflectionFactor;
            uint32_t maxSteps;
            uint32_t binaryRefinement;
            float    stride;
            float    thickness;
            uint32_t toneMapOperator;
        };

        vrf::fg::PassPipeline makeFullscreenPipeline(vrf::RenderDevice&                     device,
                                                     const ShaderCache&                     shaders,
                                                     const char*                            shader,
                                                     const VriFormat                        format,
                                                     const std::vector<vrf::ShaderKeyword>& keywords,
                                                     const uint32_t                         pushConstantSize = 0)
        {
            auto vs = shaders.resolve(shader, vrf::ShaderStage::Vertex, keywords);
            auto fs = shaders.resolve(shader, vrf::ShaderStage::Fragment, keywords);
            if (!vs || !fs)
            {
                vrf::LogError("{}: {}", shader, (!vs ? vs.error() : fs.error()).message);
                return {};
            }
            auto layoutInfo = buildLayoutFromReflection(device,
                                                        "PostFullscreen",
                                                        {&*vs, &*fs},
                                                        VriShaderStage_Vertex | VriShaderStage_Fragment,
                                                        pushConstantSize);
            if (!layoutInfo)
                return {};
            auto pipeline = vrf::GraphicsPipelineBuilder {}
                                .SetPipelineLayout(layoutInfo->handle)
                                .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                                .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                                .SetTopology(VriPrimitiveTopology_TriangleList)
                                .SetCullMode(VriCullMode_None)
                                .AddColorAttachment(format)
                                .Build(device);
            return pipeline ? vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false} :
                              vrf::fg::PassPipeline {};
        }
    } // namespace

    // Reads the camera block, depth and world-space normals. Returns depth unchanged if the shader
    // is unavailable.
    FrameGraphResource HbaoPass::addPass(FrameGraph&              fg,
                                         const FrameGraphResource cameraBlock,
                                         const FrameGraphResource depth,
                                         const FrameGraphResource normal,
                                         const vrf::Extent2D      extent,
                                         const Settings&          settings)
    {
        const auto fs = m_Shaders.resolve("post/hbao", vrf::ShaderStage::Fragment);
        if (!fs)
        {
            vrf::LogError("HbaoPass: {}", fs.error().message);
            return depth;
        }
        return addProfiledPass<FrameGraphResource>(
            fg,
            "HBAO",
            [&](FrameGraph::Builder& builder, FrameGraphResource& output) {
                builder.read(cameraBlock, shaderVar(*fs, "u_Camera"));
                const auto read = [&](FrameGraphResource resource, const char* name, vrf::fg::ImageAspect aspect) {
                    builder.read(resource,
                                 vrf::fg::TextureRead {
                                     .binding     = shaderVar(*fs, name),
                                     .type        = vrf::fg::TextureRead::Type::SampledImage,
                                     .imageAspect = aspect,
                                 });
                };
                read(depth, "t_Depth", vrf::fg::ImageAspect::Depth);
                read(normal, "t_Normal", vrf::fg::ImageAspect::Color);
                output = builder.create<vrf::fg::FrameGraphTexture>(
                    "HBAO",
                    {.extent = extent,
                     .format = VriFormat_R8_UNORM,
                     .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                output = builder.write(output,
                                       vrf::fg::Attachment {.index       = 0,
                                                            .imageAspect = vrf::fg::ImageAspect::Color,
                                                            .clearValue  = vrf::fg::ClearValue::One});
            },
            [this, settings, sampler = shaderVar(*fs, "s_Linear").location](
                const FrameGraphResource&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                struct PushConstants
                {
                    float   radius;
                    float   bias;
                    float   intensity;
                    float   negInvRadius2;
                    int32_t maxRadiusPixels;
                    int32_t stepCount;
                    int32_t directionCount;
                    int32_t padding0;
                } pc {
                    settings.radius,
                    settings.bias,
                    settings.intensity,
                    -1.0f / std::max(settings.radius * settings.radius, 1e-8f),
                    static_cast<int32_t>(settings.maxRadiusPixels),
                    static_cast<int32_t>(settings.stepCount),
                    static_cast<int32_t>(settings.directionCount),
                    0,
                };
                rc.SetSampler(sampler.set, sampler.binding, rc.samplers["linearClamp"]);
                const auto& pipeline = getPipeline(PipelineDesc {});
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
    }

    vrf::fg::PassPipeline HbaoPass::createPipeline(const PipelineDesc&) const
    {
        // 32 bytes: the push-constant block set in addPass (four floats, four integers).
        return makeFullscreenPipeline(m_Device, m_Shaders, "post/hbao", VriFormat_R8_UNORM, {}, 32);
    }

    // Returns the input colour unchanged when no effect is enabled.
    FrameGraphResource PostProcessPass::addPass(FrameGraph&              fg,
                                                const FrameGraphResource cameraBlock,
                                                const FrameGraphResource color,
                                                const FrameGraphResource depth,
                                                const FrameGraphResource normal,
                                                const FrameGraphResource metallicRoughnessAO,
                                                const vrf::Extent2D      extent,
                                                const Settings&          settings)
    {
        if (!settings.ssr && !settings.toneMapping && !settings.fxaa)
            return color;
        const auto fs = m_Shaders.resolve("post/post_process",
                                          vrf::ShaderStage::Fragment,
                                          {{"ENABLE_SSR", settings.ssr ? 1u : 0u},
                                           {"ENABLE_TONEMAP", settings.toneMapping ? 1u : 0u},
                                           {"ENABLE_FXAA", settings.fxaa ? 1u : 0u}});
        if (!fs)
        {
            vrf::LogError("PostProcessPass: {}", fs.error().message);
            return color;
        }
        return addProfiledPass<FrameGraphResource>(
            fg,
            "PostProcess",
            [&](FrameGraph::Builder& builder, FrameGraphResource& output) {
                builder.read(cameraBlock, shaderVar(*fs, "u_Camera"));
                const auto read = [&](FrameGraphResource resource, const char* name, vrf::fg::ImageAspect aspect) {
                    builder.read(resource,
                                 vrf::fg::TextureRead {
                                     .binding     = shaderVar(*fs, name),
                                     .type        = vrf::fg::TextureRead::Type::SampledImage,
                                     .imageAspect = aspect,
                                 });
                };
                read(color, "t_Color", vrf::fg::ImageAspect::Color);
                read(depth, "t_Depth", vrf::fg::ImageAspect::Depth);
                read(normal, "t_Normal", vrf::fg::ImageAspect::Color);
                read(metallicRoughnessAO, "t_MetallicRoughnessAO", vrf::fg::ImageAspect::Color);
                output = builder.create<vrf::fg::FrameGraphTexture>("PostColor",
                                                                    {.extent = extent,
                                                                     .format = kHdrFormat,
                                                                     .usage  = VriTextureUsage_ColorAttachment |
                                                                              VriTextureUsage_ShaderResource |
                                                                              VriTextureUsage_TransferSrc});
                output = builder.write(output,
                                       vrf::fg::Attachment {.index       = 0,
                                                            .imageAspect = vrf::fg::ImageAspect::Color,
                                                            .clearValue  = vrf::fg::ClearValue::OpaqueBlack});
            },
            [this, settings, sampler = shaderVar(*fs, "s_Linear").location](
                const FrameGraphResource&, FrameGraphPassResources&, void* ctx) {
                auto&                   rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                const PostPushConstants pc {
                    settings.reflectionFactor,
                    settings.maxSteps,
                    settings.binaryRefinement,
                    settings.stride,
                    settings.thickness,
                    settings.toneMapOperator,
                };
                rc.SetSampler(sampler.set, sampler.binding, rc.samplers["linearClamp"]);
                const auto& pipeline = getPipeline(PipelineDesc {settings.ssr, settings.toneMapping, settings.fxaa});
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
    }

    vrf::fg::PassPipeline PostProcessPass::createPipeline(const PipelineDesc& settings) const
    {
        const std::vector<vrf::ShaderKeyword> keywords {
            {"ENABLE_SSR", settings.ssr ? 1u : 0u},
            {"ENABLE_TONEMAP", settings.toneMapping ? 1u : 0u},
            {"ENABLE_FXAA", settings.fxaa ? 1u : 0u},
        };
        return makeFullscreenPipeline(
            m_Device, m_Shaders, "post/post_process", kHdrFormat, keywords, sizeof(PostPushConstants));
    }
} // namespace pvw
