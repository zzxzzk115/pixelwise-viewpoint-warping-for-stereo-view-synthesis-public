// Compute passes of the pixel-wise warp (Sec. IV, supplementary Algs. 1-3).
//
//   ComputeWarpForwardPass   forward depth projection (Sec. IV-A, Alg. 1)
//   DepthScanlineFillPass    scanline depth filling (Sec. IV-B, Alg. 2)
//   ComputeWarpBackwardPass  backward colour reconstruction with outlier correction
//                            (Sec. IV-C and IV-D, Alg. 3)
//   HoleMaskSnapshotPass     decodes the payload into a hole mask and a depth image
//   WriteCountSnapshotPass   copies the write counts of the forward pass into an image
//
// The passes communicate through the payload buffer: one uint32 per target pixel in row-major
// order, bit 31 the hole flag, bits 0-30 the normalized depth (0 near plane, 1 far plane). The
// forward and backward projection matrices come from the warp uniform block on the blackboard.

#include "passes/compute_warp_passes.hpp"
#include "passes/pass_helpers.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"

#include <cassert>
#include <cstring>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>
#include <vrf/gpu/upload.hpp>

namespace pvw
{
    vrf::fg::PassPipeline HoleMaskSnapshotPass::createPipeline(const PipelineDesc&) const
    {
        auto shader = m_Shaders.resolve("warp/hole_mask_snapshot", vrf::ShaderStage::Compute);
        if (!shader)
        {
            vrf::LogError("HoleMaskSnapshotPass: {}", shader.error().message);
            return {};
        }
        auto layout = buildLayoutFromReflection(
            m_Device, "HoleMaskSnapshot", {&*shader}, VriShaderStage_Compute, sizeof(glm::ivec2));
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

    // Reads the payload and writes two storage textures of the target extent: WarpHoleMask
    // (R8_UNORM, 1 where the hole flag is set) and WarpForwardDepth (R32_SFLOAT, decoded depth).
    // Used for debug views and hole-masked metrics. Push constants: target size.
    HoleMaskSnapshotPass::Snapshot
    HoleMaskSnapshotPass::addPass(FrameGraph& fg, const FrameGraphResource payload, const vrf::Extent2D extent)
    {
        const auto cs = m_Shaders.resolve("warp/hole_mask_snapshot", vrf::ShaderStage::Compute);
        if (!cs)
        {
            vrf::LogError("HoleMaskSnapshotPass: {}", cs.error().message);
            return {};
        }

        return addProfiledPass<Snapshot>(
            fg,
            "HoleMaskSnapshotPass",
            [&](FrameGraph::Builder& builder, Snapshot& data) {
                builder.read(payload, shaderVar(*cs, "s_Payload"));
                const auto storage = [&](const char* name, const VriFormat format, const char* binding) {
                    auto id = builder.create<vrf::fg::FrameGraphTexture>(
                        name,
                        {.extent = extent,
                         .format = format,
                         .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
                    return builder.write(id,
                                         vrf::fg::ImageWrite {
                                             .binding     = shaderVar(*cs, binding),
                                             .imageAspect = vrf::fg::ImageAspect::Color,
                                         });
                };
                data.mask  = storage("WarpHoleMask", VriFormat_R8_UNORM, "t_Mask");
                data.depth = storage("WarpForwardDepth", VriFormat_R32_SFLOAT, "t_Depth");
            },
            [this, extent, cs = *cs](const Snapshot&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                const auto& pipeline = getPipeline(PipelineDesc {});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);

                const glm::ivec2 texSize {extent.width, extent.height};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &texSize, sizeof(texSize));

                const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });
    }

    vrf::fg::PassPipeline WriteCountSnapshotPass::createPipeline(const PipelineDesc&) const
    {
        auto shader = m_Shaders.resolve("warp/write_count_snapshot", vrf::ShaderStage::Compute);
        if (!shader)
        {
            vrf::LogError("WriteCountSnapshotPass: {}", shader.error().message);
            return {};
        }
        auto layout = buildLayoutFromReflection(
            m_Device, "WriteCountSnapshot", {&*shader}, VriShaderStage_Compute, sizeof(glm::ivec2));
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

    // Reads the count buffer of the forward pass and writes WarpWriteCount (RGBA8_UNORM, the
    // count clamped to 255 in every color channel). Push constants: target size.
    FrameGraphResource
    WriteCountSnapshotPass::addPass(FrameGraph& fg, const FrameGraphResource writeCount, const vrf::Extent2D extent)
    {
        const auto cs = m_Shaders.resolve("warp/write_count_snapshot", vrf::ShaderStage::Compute);
        if (!cs)
        {
            vrf::LogError("WriteCountSnapshotPass: {}", cs.error().message);
            return -1;
        }

        struct Data
        {
            FrameGraphResource image {-1};
        };
        return addProfiledPass<Data>(
                   fg,
                   "WriteCountSnapshotPass",
                   [&](FrameGraph::Builder& builder, Data& data) {
                       builder.read(writeCount, shaderVar(*cs, "s_WriteCount"));
                       data.image = builder.create<vrf::fg::FrameGraphTexture>(
                           "WarpWriteCount",
                           {.extent = extent,
                            .format = VriFormat_RGBA8_UNORM,
                            .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
                       data.image = builder.write(data.image,
                                                  vrf::fg::ImageWrite {
                                                      .binding     = shaderVar(*cs, "t_Count"),
                                                      .imageAspect = vrf::fg::ImageAspect::Color,
                                                  });
                   },
                   [this, extent, cs = *cs](const Data&, FrameGraphPassResources&, void* ctx) {
                       auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                       const auto& pipeline = getPipeline(PipelineDesc {});
                       if (!pipeline)
                           return;
                       rc.BindPipeline(pipeline);

                       const glm::ivec2 texSize {extent.width, extent.height};
                       rc.device.Core().CmdSetConstants(rc.cmd, 0, &texSize, sizeof(texSize));

                       const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                       rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                   })
            .image;
    }

    // Forward depth projection (Sec. IV-A, supplementary Alg. 1).
    //
    // Reads the source depth and creates the payload buffer for the target extent. The dispatch
    // covers the source extent: each thread projects one source pixel and writes its depth with an
    // atomic minimum, which keeps the nearest surface per target pixel. Push constants: target size
    // and splat kernel (0 = one pixel, 1 = 2x2 depth splatting baseline). With writeCount the
    // WRITE_COUNT variant also counts the updates issued to each target pixel in a second buffer.
    ForwardWarpData ComputeWarpForwardPass::addPass(FrameGraph&              fg,
                                                    FrameGraphBlackboard&    blackboard,
                                                    const FrameGraphResource depth,
                                                    const vrf::Extent2D      warpedExtent,
                                                    const AtomicVariant      atomicVariant,
                                                    const SplatKernel        splatKernel,
                                                    const bool               writeCount)
    {
        const auto depthExtent = fg.getDescriptor<vrf::fg::FrameGraphTexture>(depth).extent;
        const auto numPixels   = warpedExtent.width * warpedExtent.height;

        const auto warpBlock = blackboard.get<WarpUniformData>().warpMatrixBlock;

        const PipelineDesc desc {atomicVariant, writeCount};
        const auto         cs = resolveShader(desc);
        if (!cs)
        {
            vrf::LogError("ComputeWarpForwardPass: {}", cs.error().message);
            return {};
        }

        return addProfiledPass<ForwardWarpData>(
            fg,
            "ComputeWarpForwardPass",
            [&](FrameGraph::Builder& builder, ForwardWarpData& data) {
                builder.read(warpBlock, shaderVar(*cs, "u_Warp"));
                builder.read(depth,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*cs, "t_Depth"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Depth,
                             });

                data.holeDepthPayload =
                    builder.create<vrf::fg::FrameGraphBuffer>("HoleDepthPayloadBuffer",
                                                              {
                                                                  .type     = vrf::fg::BufferType::StorageBuffer,
                                                                  .stride   = sizeof(uint32_t),
                                                                  .capacity = numPixels,
                                                              });
                data.holeDepthPayload = builder.write(data.holeDepthPayload, shaderVar(*cs, "s_Payload"));
                if (writeCount)
                {
                    data.writeCount =
                        builder.create<vrf::fg::FrameGraphBuffer>("WarpWriteCountBuffer",
                                                                  {
                                                                      .type     = vrf::fg::BufferType::StorageBuffer,
                                                                      .stride   = sizeof(uint32_t),
                                                                      .capacity = numPixels,
                                                                  });
                    data.writeCount = builder.write(data.writeCount, shaderVar(*cs, "s_WriteCount"));
                }
            },
            [this, desc, depthExtent, warpedExtent, splatKernel, cs = *cs](
                const ForwardWarpData& data, FrameGraphPassResources& resources, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                // Every entry starts as a hole at depth 1 (0xFFFFFFFF). Any valid payload compares
                // smaller. The write counts start at 0.
                const auto clearBuffer = [&](const FrameGraphResource handle, const uint32_t value) {
                    auto* buffer = resources.get<vrf::fg::FrameGraphBuffer>(handle).buffer;
                    rc.TransitionBuffer(*buffer, {VriAccess_CopyDestinationWrite, VriPipelineStage_Transfer});
                    rc.device.Core().CmdClearStorageBuffer(rc.cmd, buffer->Handle(), 0, 0, value);
                    rc.TransitionBuffer(*buffer,
                                        {VriAccess_ShaderResourceStorageRead | VriAccess_ShaderResourceStorageWrite,
                                         VriPipelineStage_ComputeShader});
                };
                clearBuffer(data.holeDepthPayload, 0xFFFFFFFFu);
                if (desc.writeCount)
                    clearBuffer(data.writeCount, 0u);

                const auto& pipeline = getPipeline(desc);
                if (!pipeline)
                {
                    return;
                }
                rc.BindPipeline(pipeline);

                const ForwardConstants constants {
                    .warpedTexSize = {warpedExtent.width, warpedExtent.height},
                    .splatKernel   = static_cast<int32_t>(splatKernel),
                };
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &constants, sizeof(constants));

                const VriDispatchDesc dispatch = coverDispatch(cs, depthExtent);
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });
    }

    // ATOMIC_PLAIN_STORE replaces the atomic minimum with a plain store. The variant does not
    // resolve visibility; the atomic-cost benchmark (--benchmark-atomics) uses it to time the
    // atomic instruction. WRITE_COUNT adds the per-pixel write counter of the "Write count" view.
    vrf::Expected<vrf::ResolvedShader> ComputeWarpForwardPass::resolveShader(const PipelineDesc& desc) const
    {
        return m_Shaders.resolve("warp/warp_forward",
                                 vrf::ShaderStage::Compute,
                                 {{"ATOMIC_PLAIN_STORE", desc.atomicVariant == AtomicVariant::Store ? 1u : 0u},
                                  {"WRITE_COUNT", desc.writeCount ? 1u : 0u}});
    }

    vrf::fg::PassPipeline ComputeWarpForwardPass::createPipeline(const PipelineDesc& desc) const
    {
        auto shader = resolveShader(desc);
        if (!shader)
        {
            vrf::LogError("ComputeWarpForwardPass: {}", shader.error().message);
            return {};
        }
        auto layout = buildLayoutFromReflection(
            m_Device, "ComputeWarpForward", {&*shader}, VriShaderStage_Compute, sizeof(ForwardConstants));
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

    // Scanline depth filling (Sec. IV-B, supplementary Alg. 2).
    //
    // Updates the payload in place. Hole runs receive a depth guide and keep the hole flag;
    // isolated valid-hole-valid gaps become valid pixels. The shader derives the scan direction
    // from the forward matrix in the warp block. Push constants: target size.
    FrameGraphResource DepthScanlineFillPass::addPass(FrameGraph&           fg,
                                                      FrameGraphBlackboard& blackboard,
                                                      FrameGraphResource    holeDepthPayload,
                                                      const vrf::Extent2D   warpedExtent)
    {
        struct Data
        {
            FrameGraphResource payload {-1};
        };
        const auto warpBlock = blackboard.get<WarpUniformData>().warpMatrixBlock;

        const auto cs = resolveShader();
        if (!cs)
        {
            vrf::LogError("DepthScanlineFillPass: {}", cs.error().message);
            return holeDepthPayload;
        }

        const auto& pass = addProfiledPass<Data>(
            fg,
            "DepthScanlineFillPass",
            [&](FrameGraph::Builder& builder, Data& data) {
                builder.read(warpBlock, shaderVar(*cs, "u_Warp"));
                data.payload = builder.write(holeDepthPayload, shaderVar(*cs, "s_HoleDepth"));
            },
            [this, warpedExtent](const Data&, FrameGraphPassResources&, void* ctx) {
                auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                const auto& pipeline = getPipeline(PipelineDesc {});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);

                const glm::ivec2 size {warpedExtent.width, warpedExtent.height};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &size, sizeof(size));
                // One work group per scanline.
                const VriDispatchDesc dispatch {warpedExtent.height, 1, 1};
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                rc.resourceSet.clear();
            });
        return pass.payload;
    }

    vrf::Expected<vrf::ResolvedShader> DepthScanlineFillPass::resolveShader() const
    {
        return m_Shaders.resolve("warp/depth_scanline_fill", vrf::ShaderStage::Compute);
    }

    vrf::fg::PassPipeline DepthScanlineFillPass::createPipeline(const PipelineDesc&) const
    {
        auto shader = resolveShader();
        if (!shader)
        {
            vrf::LogError("DepthScanlineFillPass: {}", shader.error().message);
            return {};
        }
        auto layout = buildLayoutFromReflection(
            m_Device, "DepthScanlineFill", {&*shader}, VriShaderStage_Compute, sizeof(glm::ivec2));
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

    // Backward colour reconstruction with outlier correction (Sec. IV-C and IV-D, supplementary
    // Alg. 3).
    //
    // Reads the source colour, depth and geometry identifiers and the payload. Writes
    // BackwardWarped (RGBA16F, target extent): colour in rgb, and in alpha the depth/validity
    // encoding that pull-push inpainting reads. The dispatch covers the target extent.
    //
    // Shader variants: USE_DEPTH_AWARE (alpha carries depth), ENABLE_DEPTH_SCANLINE_FILL (holes
    // carry depth guides), POSTFIX_AA_DEPTH_FIX (outlier correction), VB_WARP (colour filtering and
    // outlier correction compare geometry identifiers), SKY_HOLE_MASK (the pass also updates the
    // hole mask where it resolves a sky-guided hole or creates a hole).
    BackwardWarpData ComputeWarpBackwardPass::addPass(FrameGraph&                 fg,
                                                      FrameGraphBlackboard&       blackboard,
                                                      const FrameGraphResource    color,
                                                      const FrameGraphResource    depth,
                                                      const FrameGraphResource    visibility,
                                                      FrameGraphResource          holeDepthPayload,
                                                      const vrf::Extent2D         warpedExtent,
                                                      const BackwardWarpSettings& settings)
    {
        const auto warpBlock = blackboard.get<WarpUniformData>().warpMatrixBlock;

        const PipelineDesc desc {settings.depthAware,
                                 settings.scanlineFill,
                                 settings.postfixAaDepthFix,
                                 settings.useVisibilityBuffer,
                                 settings.skyAware != 0u && settings.holeMaskValid};
        const bool         fixupHoleMask = desc.skyHoleMask;
        const auto         cs            = resolveShader(desc);
        if (!cs)
        {
            vrf::LogError("ComputeWarpBackwardPass: {}", cs.error().message);
            return {};
        }

        return addProfiledPass<BackwardWarpData>(
            fg,
            "ComputeWarpBackwardPass",
            [&](FrameGraph::Builder& builder, BackwardWarpData& data) {
                builder.read(warpBlock, shaderVar(*cs, "u_Warp"));
                builder.read(color,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*cs, "t_Color"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });
                builder.read(depth,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*cs, "t_Depth"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Depth,
                             });
                builder.read(visibility,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*cs, "t_SourceVisibility"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });

                data.backward = builder.create<vrf::fg::FrameGraphTexture>(
                    "BackwardWarped",
                    {.extent = warpedExtent,
                     .format = kWarpedFormat,
                     .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
                data.backward = builder.write(data.backward,
                                              vrf::fg::ImageWrite {
                                                  .binding     = shaderVar(*cs, "t_WarpedColor"),
                                                  .imageAspect = vrf::fg::ImageAspect::Color,
                                              });

                // The payload is read-only here. Outlier correction reads the neighbours of every
                // pixel, including across work-group borders, and keeps the corrected depth local
                // to the thread.
                builder.read(holeDepthPayload, shaderVar(*cs, "s_HoleDepth"));
                if (fixupHoleMask)
                {
                    data.holeMask = builder.write(settings.holeMask,
                                                  vrf::fg::ImageWrite {
                                                      .binding     = shaderVar(*cs, "t_HoleMask"),
                                                      .imageAspect = vrf::fg::ImageAspect::Color,
                                                  });
                }
            },
            [this, warpedExtent, settings, desc, cs = *cs, linear = shaderVar(*cs, "s_Linear").location](
                const BackwardWarpData&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                rc.SetSampler(linear.set, linear.binding, rc.samplers["linearClamp"]);

                const auto& pipeline = getPipeline(desc);
                if (!pipeline)
                {
                    return;
                }
                rc.BindPipeline(pipeline);

                // Relative depth tolerances of supplementary Eq. (1), in this order: same-surface
                // t_s (neighbour pair of the outlier test), outlier t_o (centre against the pair,
                // Eq. (2)), colour t_c (bilinear sample selection). skyAware enables skybox lookup
                // for sky-guided holes; pointSampling replaces the filtered colour by the source
                // point sample; occlusionAware enables the source visibility test and the column
                // search for hole guides.
                struct PushConstants
                {
                    float    depthSimilarityThreshold;
                    float    depthDisparityThreshold4PostFix;
                    float    depthDisparityThreshold4SamplingColor;
                    uint32_t skyAware;
                    uint32_t pointSampling;
                    uint32_t occlusionAware;
                } pushConstants {settings.depthSimilarityThreshold,
                                 settings.depthDisparityThreshold4PostFix,
                                 settings.depthDisparityThreshold4SamplingColor,
                                 settings.skyAware,
                                 settings.pointSampling ? 1u : 0u,
                                 settings.occlusionAware ? 1u : 0u};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pushConstants, sizeof(pushConstants));

                const VriDispatchDesc dispatch = coverDispatch(cs, warpedExtent);
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });
    }

    vrf::Expected<vrf::ResolvedShader> ComputeWarpBackwardPass::resolveShader(const PipelineDesc& desc) const
    {
        return m_Shaders.resolve("warp/warp_backward",
                                 vrf::ShaderStage::Compute,
                                 {
                                     {"USE_DEPTH_AWARE", desc.depthAware ? 1u : 0u},
                                     {"ENABLE_DEPTH_SCANLINE_FILL", desc.scanlineFill ? 1u : 0u},
                                     {"POSTFIX_AA_DEPTH_FIX", desc.postfixAaDepthFix ? 1u : 0u},
                                     {"VB_WARP", desc.useVisibilityBuffer ? 1u : 0u},
                                     {"SKY_HOLE_MASK", desc.skyHoleMask ? 1u : 0u},
                                 });
    }

    vrf::fg::PassPipeline ComputeWarpBackwardPass::createPipeline(const PipelineDesc& desc) const
    {
        auto shader = resolveShader(desc);
        if (!shader)
        {
            vrf::LogError("ComputeWarpBackwardPass: {}", shader.error().message);
            return {};
        }
        // Push-constant size: three depth thresholds and three integer controls.
        auto layout = buildLayoutFromReflection(m_Device,
                                                "ComputeWarpBackward",
                                                {&*shader},
                                                VriShaderStage_Compute,
                                                sizeof(float) * 3 + sizeof(uint32_t) * 3);
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

} // namespace pvw
