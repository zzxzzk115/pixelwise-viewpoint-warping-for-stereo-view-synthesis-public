// MetricsPass: the FLIP prefilter and final passes, their reduces, and the filter radii.
//
// FLIP: Andersson et al., "FLIP: A Difference Evaluator for Alternating Images", 2020.

#include "passes/metrics_pass.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"

#include "metrics_pass_internal.hpp"

#include <cmath>

#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>

namespace pvw
{
    namespace
    {
        // Pixels per degree for the default viewing conditions of the FLIP reference implementation
        // (0.7 m viewing distance, 3840 pixels across a 0.7 m wide display): 3840 * pi / 180.
        constexpr float kDefaultPpd = 67.02064327658225f;

        // Spatial filter radius of the FLIP reference implementation: 3 * sqrt(maxScale / (2 pi^2))
        // * ppd, with the largest of the six Gaussian scale parameters (0.04).
        [[nodiscard]] int32_t spatialRadiusFor(const float ppd)
        {
            constexpr double kPiSq = 3.14159265358979323846 * 3.14159265358979323846;
            return static_cast<int32_t>(std::ceil(3.0 * std::sqrt(0.04 / (2.0 * kPiSq)) * ppd));
        }

        // Feature filter radius of the FLIP reference implementation: ceil(3 * 0.5 * gw * ppd) with
        // gw = 0.082.
        [[nodiscard]] int32_t featureRadiusFor(const float ppd)
        {
            return static_cast<int32_t>(std::ceil(3.0 * 0.5 * 0.082 * ppd));
        }
    } // namespace

    // FLIP in two compute passes over the image extent. The prefilter pass runs the horizontal half
    // of the separable spatial and feature filters for both images. The final pass runs the
    // vertical half, forms the per-pixel error and writes the partial sums and, optionally, the
    // error map.
    FrameGraphResource MetricsPass::addFlipPasses(FrameGraph&              fg,
                                                  const FrameGraphResource reference,
                                                  const FrameGraphResource test,
                                                  const vrf::Extent2D      extent,
                                                  const FrameGraphResource holeMask,
                                                  const FrameGraphResource accumId,
                                                  const uint32_t           groupsX,
                                                  const uint32_t           numGroups,
                                                  const bool               errorMap)
    {
        const auto prefilter = resolveShader(PipelineDesc {Kind::FlipPrefilter});
        const auto final     = resolveShader(PipelineDesc {Kind::FlipFinal, errorMap});
        const auto reduce    = resolveShader(PipelineDesc {Kind::Reduce});
        if (!prefilter || !final || !reduce)
        {
            vrf::LogError("MetricsPass: FLIP shaders unavailable");
            return {-1};
        }

        const FlipConstants constants {
            .texSize       = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height)},
            .ppd           = kDefaultPpd,
            .spatialRadius = spatialRadiusFor(kDefaultPpd),
            .featureRadius = featureRadiusFor(kDefaultPpd),
            .groupsX       = static_cast<int32_t>(groupsX),
            .numGroups     = static_cast<int32_t>(numGroups),
            .pad1          = 0,
        };

        struct PrefilterData
        {
            FrameGraphResource spatialRef {-1};
            FrameGraphResource spatialTest {-1};
            FrameGraphResource featureRef {-1};
            FrameGraphResource featureTest {-1};
        };

        // The four intermediates are RGBA32F: half precision is insufficient for the range of YCxCz
        // and for the feature derivatives.
        const auto intermediates = addProfiledPass<PrefilterData>(
            fg,
            "FlipPrefilterPass",
            [&](FrameGraph::Builder& builder, PrefilterData& data) {
                builder.read(reference,
                             vrf::fg::TextureRead {
                                 .binding = shaderVar(*prefilter, "t_Reference"),
                                 .type    = vrf::fg::TextureRead::Type::SampledImage,
                             });
                builder.read(test,
                             vrf::fg::TextureRead {
                                 .binding = shaderVar(*prefilter, "t_Test"),
                                 .type    = vrf::fg::TextureRead::Type::SampledImage,
                             });
                const auto storageTarget = [&](const char* name, const char* binding) {
                    const auto handle = builder.create<vrf::fg::FrameGraphTexture>(
                        name,
                        {.extent = extent,
                         .format = VriFormat_RGBA32_SFLOAT,
                         .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
                    return builder.write(handle,
                                         vrf::fg::ImageWrite {
                                             .binding     = shaderVar(*prefilter, binding),
                                             .imageAspect = vrf::fg::ImageAspect::Color,
                                         });
                };
                data.spatialRef  = storageTarget("FlipSpatialRef", "t_SpatialRef");
                data.spatialTest = storageTarget("FlipSpatialTest", "t_SpatialTest");
                data.featureRef  = storageTarget("FlipFeatureRef", "t_FeatureRef");
                data.featureTest = storageTarget("FlipFeatureTest", "t_FeatureTest");
            },
            [this, extent, constants, cs = *prefilter](const PrefilterData&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                const auto& pipeline = getPipeline(PipelineDesc {Kind::FlipPrefilter});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &constants, sizeof(constants));
                const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });

        struct FinalData
        {
            FrameGraphResource partials {-1};
            FrameGraphResource errorMap {-1};
        };
        const auto finalData = addProfiledPass<FinalData>(
            fg,
            "FlipFinalPass",
            [&](FrameGraph::Builder& builder, FinalData& data) {
                const auto readTex = [&](const FrameGraphResource handle, const char* name) {
                    builder.read(handle,
                                 vrf::fg::TextureRead {
                                     .binding = shaderVar(*final, name),
                                     .type    = vrf::fg::TextureRead::Type::SampledImage,
                                 });
                };
                readTex(intermediates.spatialRef, "t_SpatialRef");
                readTex(intermediates.spatialTest, "t_SpatialTest");
                readTex(intermediates.featureRef, "t_FeatureRef");
                readTex(intermediates.featureTest, "t_FeatureTest");
                data.partials =
                    builder.create<vrf::fg::FrameGraphBuffer>("FlipPartials",
                                                              {
                                                                  .type     = vrf::fg::BufferType::StorageBuffer,
                                                                  .stride   = sizeof(float) * 4,
                                                                  .capacity = numGroups * 2,
                                                              });
                data.partials = builder.write(data.partials, shaderVar(*final, "s_Partials"));
                builder.read(holeMask,
                             vrf::fg::TextureRead {
                                 .binding = shaderVar(*final, "t_HoleMask"),
                                 .type    = vrf::fg::TextureRead::Type::SampledImage,
                             });
                if (errorMap)
                {
                    data.errorMap = builder.create<vrf::fg::FrameGraphTexture>(
                        "FlipErrorMap",
                        {.extent = extent,
                         .format = VriFormat_RGBA8_UNORM,
                         .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
                    data.errorMap = builder.write(data.errorMap,
                                                  vrf::fg::ImageWrite {
                                                      .binding     = shaderVar(*final, "t_ErrorMap"),
                                                      .imageAspect = vrf::fg::ImageAspect::Color,
                                                  });
                }
            },
            [this, extent, constants, errorMap, cs = *final](const FinalData&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                const auto& pipeline = getPipeline(PipelineDesc {Kind::FlipFinal, errorMap});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &constants, sizeof(constants));
                const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });
        const auto flipPartials = finalData.partials;

        addReducePass(fg, flipPartials, accumId, *reduce, numGroups, 0, 2, false, false, "FlipReduceFrame");
        // Last reduce of the frame, followed by the readback. The temporal-change slots are written
        // by addFlickerPass, which is added before this pass in frames that use it.
        addReducePass(fg, flipPartials, accumId, *reduce, numGroups, numGroups, 3, false, true, "FlipReduceHole");
        return finalData.errorMap;
    }
} // namespace pvw
