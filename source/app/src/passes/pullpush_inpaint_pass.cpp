// Depth-aware pull-push inpainting (Sec. V-D, supplementary Sec. 1.4 and Alg. 4), after Gortler
// et al., "The Lumigraph" (1996) and dos Anjos et al., "Metameric Inpainting for Image Warping"
// (2023).
//
// The pull passes build the pyramid from fine to coarse (PULL in Alg. 4, inpaint/pull.slang).
// The push passes fill holes from coarse to fine (PUSH in Alg. 4, inpaint/push.slang).
//
// Pass structure for N levels, level 0 being the warped image:
//   coarsening, levels 1..N-1  raster pass per level; reads level l-1, creates level l at half
//                              the extent
//   filling, levels N-2..1     raster pass per level; reads the coarsened level l and the
//                              filled level l+1, creates the filled level l
//   filling, level 0           after compute warping, a compute pass that updates the warped
//                              image in place; after mesh warping, a raster pass as above
//
// All levels use the format of the input. Alpha carries the depth/validity encoding.

#include "passes/pullpush_inpaint_pass.hpp"
#include "passes/pass_helpers.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>
#include <vrf/gpu/upload.hpp>

namespace pvw
{
    namespace
    {
        // Depth tolerance per level, supplementary Eq. (3): min(depthThreshold * 2^l, 0.1).
        constexpr float kDepthThresholdLodScale = 2.0f;
        constexpr float kDepthThresholdMax      = 0.1f;

        // Tolerance for level `lod`. Both shaders receive as pc.lod the finer of the two levels
        // they relate: the source level when coarsening, the level being filled when filling.
        float levelDepthThreshold(const PullPushInpaintPass::Settings& s, const int lod)
        {
            if (lod <= 0)
                return s.depthThreshold;
            return std::min(s.depthThreshold * std::pow(kDepthThresholdLodScale, static_cast<float>(lod)),
                            kDepthThresholdMax);
        }
    } // namespace

    FrameGraphResource
    PullPushInpaintPass::addPass(FrameGraph& fg, const FrameGraphResource input, const Settings& settings)
    {
        const auto inputDesc = fg.getDescriptor<vrf::fg::FrameGraphTexture>(input);

        // Level extents: each dimension halves, with a minimum of 1. maxLevels = 0 continues until
        // the larger dimension reaches 1.
        std::vector<vrf::Extent2D> sizes;
        sizes.push_back(inputDesc.extent);
        {
            vrf::Extent2D  size   = inputDesc.extent;
            const uint32_t chain  = mipChainLength(inputDesc.extent);
            uint32_t       levels = settings.maxLevels == 0 ? chain : std::min(settings.maxLevels, chain);
            levels                = std::max<uint32_t>(levels, 2);
            for (uint32_t i = 1; i < levels; ++i)
            {
                size = {std::max(size.width / 2, 1u), std::max(size.height / 2, 1u)};
                sizes.push_back(size);
            }
        }
        const auto levels = static_cast<uint32_t>(sizes.size());

        struct LevelData
        {
            FrameGraphResource texture;
        };

        const PipelineDesc pullDesc = descFor(settings, false, false, inputDesc.format);
        const PipelineDesc pushDesc = descFor(settings, true, false, inputDesc.format);
        const auto         pullFs   = resolveShader(pullDesc);
        const auto         pushFs   = resolveShader(pushDesc);
        if (!pullFs || !pushFs)
        {
            vrf::LogError("PullPushInpaintPass: {}", (!pullFs ? pullFs.error() : pushFs.error()).message);
            return FrameGraphResource {-1};
        }

        // Coarsening passes (PULL in Alg. 4). Alpha is point-sampled.
        std::vector<FrameGraphResource> pullTemps(levels);
        pullTemps[0] = input;
        for (uint32_t lod = 1; lod < levels; ++lod)
        {
            const auto  source = pullTemps[lod - 1];
            const auto& pass   = addProfiledPass<LevelData>(
                fg,
                "PullPushInpaint - Pull",
                [&, lod](FrameGraph::Builder& builder, LevelData& data) {
                    builder.read(source,
                                 vrf::fg::TextureRead {
                                       .binding     = shaderVar(*pullFs, "t_Point"),
                                       .type        = vrf::fg::TextureRead::Type::SampledImage,
                                       .imageAspect = vrf::fg::ImageAspect::Color,
                                 });
                    data.texture = builder.create<vrf::fg::FrameGraphTexture>(
                        "PullLevel",
                        {.extent = sizes[lod],
                           .format = inputDesc.format,
                           .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                    data.texture = builder.write(data.texture,
                                                 vrf::fg::Attachment {
                                                       .index       = 0,
                                                       .imageAspect = vrf::fg::ImageAspect::Color,
                                                       .clearValue  = vrf::fg::ClearValue::OpaqueBlack,
                                                 });
                },
                [this, lod, settings, pullDesc, point = shaderVar(*pullFs, "s_Point").location](
                    const LevelData&, FrameGraphPassResources&, void* ctx) {
                    auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                    rc.SetSampler(point.set, point.binding, rc.samplers["nearestClamp"]);

                    struct PushConstants
                    {
                        int      lod;
                        float    depthThreshold;
                        uint32_t skyMode;
                    } pullConstants {static_cast<int>(lod) - 1,
                                     levelDepthThreshold(settings, static_cast<int>(lod) - 1),
                                     settings.skyMode};

                    const auto& pipeline = getPipeline(pullDesc);
                    if (!pipeline)
                    {
                        return;
                    }
                    rc.device.Core().CmdSetPipelineLayout(rc.cmd, pipeline.layout->handle);
                    rc.device.Core().CmdSetPipeline(rc.cmd, pipeline.pipeline);
                    rc.BeginRendering();
                    rc.BindSingleDescriptorSet(pipeline, 0);
                    rc.device.Core().CmdSetConstants(rc.cmd, 0, &pullConstants, sizeof(pullConstants));
                    const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                    rc.device.Core().CmdDraw(rc.cmd, &draw);
                    rc.EndRendering();
                    rc.resourceSet.clear();
                });
            pullTemps[lod] = pass.texture;
        }

        // Filling passes (PUSH in Alg. 4), from the coarsest level down to level 0.
        std::vector<FrameGraphResource> pushTemps(levels);
        pushTemps[levels - 1] = pullTemps[levels - 1];
        for (int lod = static_cast<int>(levels) - 2; lod >= 0; --lod)
        {
            const auto current = pullTemps[lod];
            const auto next    = pushTemps[lod + 1];

            // Level 0 after compute warping: a compute pass over the image extent reads and writes
            // the warped image in place and stores only the pixels it fills (Sec. V-D). The mesh
            // warp output has no storage usage and takes the raster path below. The input texture
            // then holds the inpainted result, so a view of the image before inpainting needs a
            // copy.
            if (lod == 0 && settings.useComputeWarping)
            {
                const PipelineDesc finestDesc = descFor(settings, true, true, inputDesc.format);
                const auto         finestCs   = resolveShader(finestDesc);
                if (!finestCs)
                {
                    vrf::LogError("PullPushInpaintPass: {}", finestCs.error().message);
                    return FrameGraphResource {-1};
                }
                const auto& finest = addProfiledPass<LevelData>(
                    fg,
                    "PullPushInpaint - Push",
                    [&](FrameGraph::Builder& builder, LevelData& data) {
                        builder.read(next,
                                     vrf::fg::TextureRead {
                                         .binding     = shaderVar(*finestCs, "t_Next"),
                                         .type        = vrf::fg::TextureRead::Type::SampledImage,
                                         .imageAspect = vrf::fg::ImageAspect::Color,
                                     });
                        data.texture = builder.write(current,
                                                     vrf::fg::ImageWrite {
                                                         .binding     = shaderVar(*finestCs, "u_Inplace"),
                                                         .imageAspect = vrf::fg::ImageAspect::Color,
                                                     });
                    },
                    [this,
                     settings,
                     finestDesc,
                     extent = sizes[0],
                     cs     = *finestCs,
                     point  = shaderVar(*finestCs, "s_Point").location,
                     linear = shaderVar(*finestCs, "s_Linear").location](
                        const LevelData&, FrameGraphPassResources&, void* ctx) {
                        auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                        rc.SetSampler(point.set, point.binding, rc.samplers["nearestClamp"]);
                        rc.SetSampler(linear.set, linear.binding, rc.samplers["linearClamp"]);

                        struct PushConstants
                        {
                            int      lod;
                            float    depthThreshold;
                            uint32_t skyMode;
                        } pullConstants {0, settings.depthThreshold, settings.skyMode};

                        const auto& pipeline = getPipeline(finestDesc);
                        if (!pipeline)
                            return;
                        rc.BindPipeline(pipeline);
                        rc.device.Core().CmdSetConstants(rc.cmd, 0, &pullConstants, sizeof(pullConstants));
                        const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                        rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                        rc.resourceSet.clear();
                    });
                pushTemps[0] = finest.texture;
                continue;
            }

            const auto& pass = addProfiledPass<LevelData>(
                fg,
                "PullPushInpaint - Push",
                [&, lod](FrameGraph::Builder& builder, LevelData& data) {
                    builder.read(current,
                                 vrf::fg::TextureRead {
                                     .binding     = shaderVar(*pushFs, "t_Cur"),
                                     .type        = vrf::fg::TextureRead::Type::SampledImage,
                                     .imageAspect = vrf::fg::ImageAspect::Color,
                                 });
                    builder.read(next,
                                 vrf::fg::TextureRead {
                                     .binding     = shaderVar(*pushFs, "t_Next"),
                                     .type        = vrf::fg::TextureRead::Type::SampledImage,
                                     .imageAspect = vrf::fg::ImageAspect::Color,
                                 });
                    data.texture = builder.create<vrf::fg::FrameGraphTexture>(
                        "PushLevel",
                        {.extent = sizes[lod],
                         .format = inputDesc.format,
                         .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                    data.texture = builder.write(data.texture,
                                                 vrf::fg::Attachment {
                                                     .index       = 0,
                                                     .imageAspect = vrf::fg::ImageAspect::Color,
                                                     .clearValue  = vrf::fg::ClearValue::OpaqueBlack,
                                                 });
                },
                [this,
                 lod,
                 settings,
                 pushDesc,
                 point = shaderVar(*pushFs, "s_Point").location,
                 linear =
                     shaderVar(*pushFs, "s_Linear").location](const LevelData&, FrameGraphPassResources&, void* ctx) {
                    auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                    rc.SetSampler(point.set, point.binding, rc.samplers["nearestClamp"]);
                    rc.SetSampler(linear.set, linear.binding, rc.samplers["linearClamp"]);

                    struct PushConstants
                    {
                        int      lod;
                        float    depthThreshold;
                        uint32_t skyMode;
                    } pullConstants {lod, levelDepthThreshold(settings, lod), settings.skyMode};

                    const auto& pipeline = getPipeline(pushDesc);
                    if (!pipeline)
                    {
                        return;
                    }
                    rc.device.Core().CmdSetPipelineLayout(rc.cmd, pipeline.layout->handle);
                    rc.device.Core().CmdSetPipeline(rc.cmd, pipeline.pipeline);
                    rc.BeginRendering();
                    rc.BindSingleDescriptorSet(pipeline, 0);
                    rc.device.Core().CmdSetConstants(rc.cmd, 0, &pullConstants, sizeof(pullConstants));
                    const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                    rc.device.Core().CmdDraw(rc.cmd, &draw);
                    rc.EndRendering();
                    rc.resourceSet.clear();
                });
            pushTemps[lod] = pass.texture;
        }

        return pushTemps[0];
    }

    PullPushInpaintPass::PipelineDesc PullPushInpaintPass::descFor(const Settings& settings,
                                                                   const bool      push,
                                                                   const bool      computeFinest,
                                                                   const VriFormat format)
    {
        return {.push              = push,
                .computeFinest     = computeFinest,
                .format            = format,
                .depthAware        = settings.depthAware,
                .useComputeWarping = settings.useComputeWarping,
                .scanlineFill      = settings.scanlineFill,
                .gridSize          = settings.gridSize};
    }

    // The coarsening shader aggregates gridSize x gridSize samples (N in Sec. V-D). 2 is the
    // default and has no keyword.
    std::vector<vrf::ShaderKeyword> PullPushInpaintPass::keywordsFor(const PipelineDesc& desc)
    {
        std::vector<vrf::ShaderKeyword> keywords {
            {"USE_DEPTH_AWARE", desc.depthAware ? 1u : 0u},
            {"USE_COMPUTE_WARPING", desc.useComputeWarping ? 1u : 0u},
            {"ENABLE_DEPTH_SCANLINE_FILL", (desc.useComputeWarping && desc.scanlineFill) ? 1u : 0u},
        };
        if (!desc.push)
        {
            keywords.push_back({"INDEX_COUNT_4", desc.gridSize == 4 ? 1u : 0u});
            keywords.push_back({"INDEX_COUNT_8", desc.gridSize == 8 ? 1u : 0u});
        }
        return keywords;
    }

    vrf::Expected<vrf::ResolvedShader> PullPushInpaintPass::resolveShader(const PipelineDesc& desc) const
    {
        if (desc.computeFinest)
            return m_Shaders.resolve("inpaint/push", vrf::ShaderStage::Compute, keywordsFor(desc));
        return m_Shaders.resolve(
            desc.push ? "inpaint/push" : "inpaint/pull", vrf::ShaderStage::Fragment, keywordsFor(desc));
    }

    vrf::fg::PassPipeline PullPushInpaintPass::createPipeline(const PipelineDesc& desc) const
    {
        const bool      push     = desc.push;
        const VriFormat format   = desc.format;
        const auto      keywords = keywordsFor(desc);

        struct PushConstants
        {
            int      lod;
            float    depthThreshold;
            uint32_t skyMode;
        };

        if (desc.computeFinest)
        {
            auto cs = resolveShader(desc);
            if (!cs)
            {
                vrf::LogError("PullPushInpaintPass: {}", cs.error().message);
                return {};
            }
            // The compute entry reads the current level through u_Inplace. t_Cur (binding 0) is not
            // bound and is left out of the layout.
            auto layout = buildLayoutFromReflection(m_Device,
                                                    "PullPushInpaint.finest",
                                                    {&*cs},
                                                    VriShaderStage_Compute,
                                                    sizeof(PushConstants),
                                                    {{.set = 0, .binding = 0, .unbound = true}});
            if (!layout)
                return {};
            return makeComputePipeline(m_Device, *cs, std::move(layout));
        }

        const char* shaderId = push ? "inpaint/push" : "inpaint/pull";
        auto        vs       = m_Shaders.resolve(shaderId, vrf::ShaderStage::Vertex, keywords);
        auto        fs       = resolveShader(desc);
        if (!vs || !fs)
        {
            vrf::LogError("PullPushInpaintPass: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        // u_Inplace (binding 5) belongs to the compute entry of push.slang, but the reflection of
        // the fragment variant reports it as well. The raster path does not bind it, so it is left
        // out of the layout.
        auto layout = push ? buildLayoutFromReflection(m_Device,
                                                       "PullPushInpaint.push",
                                                       {&*vs, &*fs},
                                                       VriShaderStage_Vertex | VriShaderStage_Fragment,
                                                       sizeof(PushConstants),
                                                       {{.set = 0, .binding = 5, .unbound = true}}) :
                             buildLayoutFromReflection(m_Device,
                                                       "PullPushInpaint.pull",
                                                       {&*vs, &*fs},
                                                       VriShaderStage_Vertex | VriShaderStage_Fragment,
                                                       sizeof(PushConstants));
        if (!layout)
        {
            return {};
        }

        vrf::GraphicsPipelineBuilder pipelineBuilder;
        pipelineBuilder.SetPipelineLayout(layout->handle)
            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
            .SetTopology(VriPrimitiveTopology_TriangleList)
            .SetCullMode(VriCullMode_None)
            .AddColorAttachment(format);
        auto pipeline = pipelineBuilder.Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("PullPushInpaintPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layout), false};
    }
} // namespace pvw
