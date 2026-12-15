// Fullscreen blit between frame-graph textures (present/blit). The fragment stage samples a
// window of the source, optionally applies display gamma, and writes rgb with alpha 1.

#include "passes/blit_pass.hpp"
#include "passes/pass_profiling.hpp"

#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>

#include "passes/shader_layout.hpp"

namespace pvw
{
    // Draws into an existing target (colour attachment 0, optionally one array layer). The pass is
    // marked as a side effect, so the frame graph does not cull it.
    FrameGraphResource BlitPass::addPass(FrameGraph&                   fg,
                                         const FrameGraphResource      source,
                                         FrameGraphResource            target,
                                         const VriFormat               targetFormat,
                                         const bool                    gammaCorrection,
                                         const std::optional<uint32_t> targetLayer,
                                         const glm::vec4               sourceUvRect)
    {
        struct Data
        {
            FrameGraphResource target;
        };
        // Nearest filtering when magnifying, so a low-resolution source keeps its texels. Linear
        // filtering when minifying.
        const auto srcExtent  = fg.getDescriptor<vrf::fg::FrameGraphTexture>(source).extent;
        const auto dstExtent  = fg.getDescriptor<vrf::fg::FrameGraphTexture>(target).extent;
        const bool magnifying = dstExtent.width > srcExtent.width || dstExtent.height > srcExtent.height;
        const auto vs         = m_Shaders.resolve(
            "present/blit", vrf::ShaderStage::Vertex, {{"GAMMA_CORRECTION", gammaCorrection ? 1u : 0u}});
        const auto fs = m_Shaders.resolve(
            "present/blit", vrf::ShaderStage::Fragment, {{"GAMMA_CORRECTION", gammaCorrection ? 1u : 0u}});
        if (!vs || !fs)
        {
            vrf::LogError("BlitPass: shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return target;
        }

        const auto& pass = addProfiledPass<Data>(
            fg,
            "BlitPass",
            [&](FrameGraph::Builder& builder, Data& data) {
                builder.read(source,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*fs, "t_Source"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });
                data.target = builder.write(
                    target,
                    vrf::fg::Attachment {.index = 0, .imageAspect = vrf::fg::ImageAspect::Color, .layer = targetLayer});
                builder.setSideEffect();
            },
            [this,
             targetFormat,
             gammaCorrection,
             sourceUvRect,
             magnifying,
             sampler = shaderVar(*fs, "s_Linear").location](const Data&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                rc.SetSampler(sampler.set, sampler.binding, rc.samplers[magnifying ? "nearestClamp" : "linearClamp"]);
                const auto& pipeline = getPipeline(PipelineDesc {targetFormat, gammaCorrection});
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                // Push constants: source window as uv offset (xy) and uv scale (zw).
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &sourceUvRect, sizeof(sourceUvRect));
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
        return pass.target;
    }

    // Copies the source rgb into a new texture of the same extent and format. Keeps an image that a
    // later pass updates in place.
    FrameGraphResource BlitPass::addSnapshotPass(FrameGraph& fg, const FrameGraphResource source, const bool keepAlpha)
    {
        const std::vector<vrf::ShaderKeyword> keywords {{"GAMMA_CORRECTION", 0u}, {"KEEP_ALPHA", keepAlpha ? 1u : 0u}};

        const auto srcDesc = fg.getDescriptor<vrf::fg::FrameGraphTexture>(source);
        const auto fs      = m_Shaders.resolve("present/blit", vrf::ShaderStage::Fragment, keywords);
        if (!fs)
        {
            vrf::LogError("BlitPass: shader resolve failed: {}", fs.error().message);
            return source;
        }

        struct Data
        {
            FrameGraphResource target;
        };
        const auto& pass = addProfiledPass<Data>(
            fg,
            "BlitPass - snapshot",
            [&](FrameGraph::Builder& builder, Data& data) {
                builder.read(source,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*fs, "t_Source"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });
                data.target = builder.create<vrf::fg::FrameGraphTexture>(
                    "BlitSnapshot",
                    {.extent = srcDesc.extent,
                     .format = srcDesc.format,
                     .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                data.target = builder.write(data.target,
                                            vrf::fg::Attachment {
                                                .index       = 0,
                                                .imageAspect = vrf::fg::ImageAspect::Color,
                                                .clearValue  = vrf::fg::ClearValue::Zero,
                                            });
            },
            [this, keepAlpha, format = srcDesc.format, sampler = shaderVar(*fs, "s_Linear").location](
                const Data&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                // Source and target have the same extent, so nearest filtering copies texels
                // exactly.
                rc.SetSampler(sampler.set, sampler.binding, rc.samplers["nearestClamp"]);
                const auto& pipeline = getPipeline(PipelineDesc {format, false, keepAlpha});
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                constexpr glm::vec4 fullSource {0.0f, 0.0f, 1.0f, 1.0f};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &fullSource, sizeof(fullSource));
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
        return pass.target;
    }

    vrf::fg::PassPipeline BlitPass::createPipeline(const PipelineDesc& desc) const
    {
        const std::vector<vrf::ShaderKeyword> keywords {{"GAMMA_CORRECTION", desc.gammaCorrection ? 1u : 0u},
                                                        {"KEEP_ALPHA", desc.keepAlpha ? 1u : 0u}};

        auto vs = m_Shaders.resolve("present/blit", vrf::ShaderStage::Vertex, keywords);
        auto fs = m_Shaders.resolve("present/blit", vrf::ShaderStage::Fragment, keywords);
        if (!vs || !fs)
        {
            vrf::LogError("BlitPass: shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        auto layoutInfo = buildLayoutFromReflection(
            m_Device, "BlitPass", {&*vs, &*fs}, VriShaderStage_Vertex | VriShaderStage_Fragment, sizeof(glm::vec4));
        if (!layoutInfo)
            return {};

        auto pipeline = vrf::GraphicsPipelineBuilder {}
                            .SetPipelineLayout(layoutInfo->handle)
                            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                            .SetTopology(VriPrimitiveTopology_TriangleList)
                            .SetCullMode(VriCullMode_None)
                            .AddColorAttachment(desc.targetFormat)
                            .Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("BlitPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false};
    }
} // namespace pvw
