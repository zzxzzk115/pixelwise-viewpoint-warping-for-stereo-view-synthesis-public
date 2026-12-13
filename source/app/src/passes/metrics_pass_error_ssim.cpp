// MetricsPass: the squared-error and SSIM pass with its reduces, and the conversion of the
// accumulator readback to RMSE, PSNR, SSIM, FLIP and temporal-change values.
//
// SSIM: Wang et al., "Image Quality Assessment: From Error Visibility to Structural
// Similarity", 2004.

#include "passes/metrics_pass.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"

#include "metrics_pass_internal.hpp"

#include <cmath>
#include <utility>

#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_import.hpp>
#include <vrf/fg/framegraph_texture.hpp>

namespace pvw
{
    // Adds the squared-error/SSIM pass, the FLIP passes and their reduces, and the readback of the
    // accumulator. Returns the FLIP error map (RGBA8) when errorMap is set, otherwise an invalid
    // handle.
    FrameGraphResource MetricsPass::addPass(FrameGraph&              fg,
                                            const FrameGraphResource reference,
                                            const FrameGraphResource test,
                                            const FrameGraphResource holeMask,
                                            const vrf::Extent2D      extent,
                                            const bool               errorMap)
    {
        const auto metrics = resolveShader(PipelineDesc {Kind::Metrics});
        const auto reduce  = resolveShader(PipelineDesc {Kind::Reduce});
        if (!metrics || !reduce)
        {
            vrf::LogError("MetricsPass: shaders unavailable");
            return {-1};
        }

        // FrameGraph::Builder does not validate resource handles, so negative handles are rejected
        // here.
        const auto invalid = [](const char* what, const FrameGraphResource id) {
            if (id >= 0)
                return false;
            vrf::LogError("MetricsPass: {} is not a valid framegraph resource ({}) - skipping the "
                          "metric passes for this frame; the stage that should produce it did not",
                          what,
                          id);
            return true;
        };
        if (invalid("reference", reference) || invalid("test", test) || invalid("holeMask", holeMask))
            return {-1};

        const uint32_t groupsX   = (extent.width + kGroupSizeX - 1) / kGroupSizeX;
        const uint32_t groupsY   = (extent.height + kGroupSizeY - 1) / kGroupSizeY;
        const uint32_t numGroups = groupsX * groupsY;

        if (!ensureAccumulator())
            return {-1};

        struct MetricsData
        {
            FrameGraphResource partials {-1};
        };

        const auto partials =
            addProfiledPass<MetricsData>(
                fg,
                "ImageMetricsPass",
                [&](FrameGraph::Builder& builder, MetricsData& data) {
                    builder.read(reference,
                                 vrf::fg::TextureRead {
                                     .binding = shaderVar(*metrics, "t_Reference"),
                                     .type    = vrf::fg::TextureRead::Type::SampledImage,
                                 });
                    builder.read(test,
                                 vrf::fg::TextureRead {
                                     .binding = shaderVar(*metrics, "t_Test"),
                                     .type    = vrf::fg::TextureRead::Type::SampledImage,
                                 });
                    data.partials =
                        builder.create<vrf::fg::FrameGraphBuffer>("MetricsPartials",
                                                                  {
                                                                      .type     = vrf::fg::BufferType::StorageBuffer,
                                                                      .stride   = sizeof(float) * 4,
                                                                      .capacity = numGroups * 2,
                                                                  });
                    data.partials = builder.write(data.partials, shaderVar(*metrics, "s_Partials"));
                    builder.read(holeMask,
                                 vrf::fg::TextureRead {
                                     .binding = shaderVar(*metrics, "t_HoleMask"),
                                     .type    = vrf::fg::TextureRead::Type::SampledImage,
                                 });
                },
                [this, extent, groupsX, numGroups, cs = *metrics](
                    const MetricsData&, FrameGraphPassResources&, void* ctx) {
                    auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                    const auto& pipeline = getPipeline(PipelineDesc {Kind::Metrics});
                    if (!pipeline)
                        return;
                    rc.BindPipeline(pipeline);

                    const MetricsConstants constants {
                        .texSize   = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height)},
                        .groupsX   = static_cast<int32_t>(groupsX),
                        .numGroups = static_cast<int32_t>(numGroups),
                    };
                    rc.device.Core().CmdSetConstants(rc.cmd, 0, &constants, sizeof(constants));

                    const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                    rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                })
                .partials;

        const auto accumId = vrf::fg::importTexture(fg, "MetricsAccum", &m_Accum);

        addReducePass(fg,
                      partials,
                      accumId,
                      *reduce,
                      numGroups,
                      0,
                      0,
                      /*accumulate*/ false,
                      /*last*/ false,
                      "MetricsReduceFrame");
        addReducePass(
            fg, partials, accumId, *reduce, numGroups, numGroups, 1, false, /*last*/ false, "MetricsReduceHole");

        return addFlipPasses(fg, reference, test, extent, holeMask, accumId, groupsX, numGroups, errorMap);
    }

    ImageMetrics MetricsPass::read() const
    {
        ImageMetrics out;
        if (m_Readback == nullptr)
            return out;

        const auto* mapped =
            static_cast<const float*>(m_Device.Core().MapBuffer(m_Readback, 0, sizeof(float) * 4 * kAccumSlots));
        if (mapped == nullptr)
            return out;

        // Each call returns one component of a full-frame slot and of its hole-mask slot.
        const auto pair = [&](const int slotFrame, const int slotHole, const int component) {
            return std::pair {static_cast<double>(mapped[slotFrame * 4 + component]),
                              static_cast<double>(mapped[slotHole * 4 + component])};
        };
        const auto [seFrame, seHole]             = pair(0, 1, 0);
        const auto [ssimSumFrame, ssimSumHole]   = pair(0, 1, 1);
        const auto [ssimCntFrame, ssimCntHole]   = pair(0, 1, 2);
        const auto [countFrame, countHole]       = pair(0, 1, 3);
        const auto [flipSumFrame, flipSumHole]   = pair(2, 3, 0);
        const auto [flipCntFrame, flipCntHole]   = pair(2, 3, 3);
        const auto [flickSumFrame, flickSumHole] = pair(4, 5, 0);
        const auto [flickCntFrame, flickCntHole] = pair(4, 5, 3);
        m_Device.Core().UnmapBuffer(m_Readback);

        if (countFrame <= 0.0)
            return out;

        // The squared error is summed over three channels, so the mean divides by 3 * pixels.
        const auto rms = [](const double sumSq, const double n) {
            return n > 0.0 ? std::sqrt(sumSq / (n * 3.0)) : 0.0;
        };
        // With a data range of 1, PSNR = -10 log10(MSE) = -20 log10(RMSE). An exact match reports
        // 0.
        const auto db   = [](const double rmse) { return rmse > 0.0 ? -20.0 * std::log10(rmse) : 0.0; };
        const auto mean = [](const double sum, const double n) { return n > 0.0 ? sum / n : 0.0; };

        out.pixels     = static_cast<uint64_t>(countFrame);
        out.ssimPixels = static_cast<uint64_t>(ssimCntFrame);
        out.holePixels = static_cast<uint64_t>(countHole);
        out.rmse       = {rms(seFrame, countFrame), rms(seHole, countHole)};
        out.psnr       = {db(out.rmse.frame), db(out.rmse.hole)};
        out.ssim       = {mean(ssimSumFrame, ssimCntFrame), mean(ssimSumHole, ssimCntHole)};
        out.flip       = {mean(flipSumFrame, flipCntFrame), mean(flipSumHole, flipCntHole)};
        // Summed over three channels, like the squared error.
        out.flicker = {mean(flickSumFrame, flickCntFrame * 3.0), mean(flickSumHole, flickCntHole * 3.0)};
        // The accumulated count is in pixels over all frame pairs; dividing by the pixel count of
        // one frame gives the number of pairs.
        out.flickerFrames = countFrame > 0.0 ? static_cast<uint64_t>(flickCntFrame / countFrame) : 0;
        out.valid         = true;
        return out;
    }
} // namespace pvw
