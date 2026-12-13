// MetricsPass: the temporal-change (flicker) pass with its history images and reduces, and the
// readback of its running totals.

#include "passes/metrics_pass.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"

#include "metrics_pass_internal.hpp"

#include <utility>

#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_import.hpp>
#include <vrf/fg/framegraph_texture.hpp>

namespace pvw
{
    // Temporal change of the test image relative to the reference:
    // mean |(T_t - T_{t-1}) - (R_t - R_{t-1})|, accumulated over consecutive frames. The previous
    // reference and test images are kept in two persistent RGBA16F textures.
    void MetricsPass::addFlickerPass(FrameGraph&              fg,
                                     const FrameGraphResource reference,
                                     const FrameGraphResource test,
                                     const FrameGraphResource holeMask,
                                     const vrf::Extent2D      extent,
                                     const uint32_t           frameIndex,
                                     const bool               recordReadback)
    {
        const auto flicker = resolveShader(PipelineDesc {Kind::Flicker});
        const auto reduce  = resolveShader(PipelineDesc {Kind::Reduce});
        if (!flicker || !reduce)
        {
            vrf::LogError("MetricsPass: flicker shaders unavailable");
            return;
        }
        if (reference < 0 || test < 0 || holeMask < 0)
            return;

        // A change of extent discards the history images and the running total.
        if (m_HistoryExtent.width != extent.width || m_HistoryExtent.height != extent.height)
        {
            m_PrevReference = {};
            m_PrevTest      = {};
            m_HistoryFrame  = kNoHistory;
            m_HistoryExtent = extent;
        }
        for (vrf::fg::Texture* history : {&m_PrevReference, &m_PrevTest})
        {
            if (*history)
                continue;
            auto created = vrf::fg::Texture::Create(
                m_Device,
                {.extent = extent,
                 .format = VriFormat_RGBA16_SFLOAT,
                 .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
            if (!created)
            {
                vrf::LogError("MetricsPass: flicker history: {}", created.error().message);
                return;
            }
            *history       = std::move(*created);
            m_HistoryFrame = kNoHistory;
        }
        if (!ensureAccumulator())
            return;

        // The history is valid only if it was written in the preceding frame. Otherwise this frame
        // stores the history and contributes nothing.
        const bool historyValid = m_HistoryFrame != kNoHistory && frameIndex == m_HistoryFrame + 1;
        m_HistoryFrame          = frameIndex;

        const uint32_t groupsX   = (extent.width + kGroupSizeX - 1) / kGroupSizeX;
        const uint32_t groupsY   = (extent.height + kGroupSizeY - 1) / kGroupSizeY;
        const uint32_t numGroups = groupsX * groupsY;

        const FlickerConstants constants {
            .texSize      = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height)},
            .groupsX      = static_cast<int32_t>(groupsX),
            .numGroups    = static_cast<int32_t>(numGroups),
            .historyValid = historyValid ? 1 : 0,
            .pad0         = 0,
        };

        struct FlickerData
        {
            FrameGraphResource partials {-1};
            FrameGraphResource prevReference {-1};
            FrameGraphResource prevTest {-1};
        };
        const auto prevRefId  = vrf::fg::importTexture(fg, "FlickerPrevReference", &m_PrevReference);
        const auto prevTestId = vrf::fg::importTexture(fg, "FlickerPrevTest", &m_PrevTest);

        const auto partials =
            addProfiledPass<FlickerData>(
                fg,
                "FlickerPass",
                [&](FrameGraph::Builder& builder, FlickerData& data) {
                    const auto sampled = [&](const FrameGraphResource handle, const char* name) {
                        builder.read(handle,
                                     vrf::fg::TextureRead {
                                         .binding = shaderVar(*flicker, name),
                                         .type    = vrf::fg::TextureRead::Type::SampledImage,
                                     });
                    };
                    sampled(reference, "t_Reference");
                    sampled(test, "t_Test");
                    sampled(holeMask, "t_HoleMask");
                    data.partials =
                        builder.create<vrf::fg::FrameGraphBuffer>("FlickerPartials",
                                                                  {
                                                                      .type     = vrf::fg::BufferType::StorageBuffer,
                                                                      .stride   = sizeof(float) * 4,
                                                                      .capacity = numGroups * 2,
                                                                  });
                    data.partials = builder.write(data.partials, shaderVar(*flicker, "s_Partials"));
                    // Each thread reads and then overwrites its own history texel. The textures are
                    // declared as writes only.
                    data.prevReference = builder.write(prevRefId,
                                                       vrf::fg::ImageWrite {
                                                           .binding     = shaderVar(*flicker, "t_PrevReference"),
                                                           .imageAspect = vrf::fg::ImageAspect::Color,
                                                       });
                    data.prevTest      = builder.write(prevTestId,
                                                  vrf::fg::ImageWrite {
                                                           .binding     = shaderVar(*flicker, "t_PrevTest"),
                                                           .imageAspect = vrf::fg::ImageAspect::Color,
                                                  });
                },
                [this, extent, constants, cs = *flicker](const FlickerData&, FrameGraphPassResources&, void* ctx) {
                    auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                    const auto& pipeline = getPipeline(PipelineDesc {Kind::Flicker});
                    if (!pipeline)
                        return;
                    rc.BindPipeline(pipeline);
                    rc.device.Core().CmdSetConstants(rc.cmd, 0, &constants, sizeof(constants));
                    const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                    rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                })
                .partials;

        // With a valid history the reduce adds to the slot. Without one it replaces the slot with a
        // zero partial, which resets the running total at the start of a sequence.
        const auto accumId = vrf::fg::importTexture(fg, "MetricsAccum", &m_Accum);
        addReducePass(fg, partials, accumId, *reduce, numGroups, 0, 4, historyValid, false, "FlickerReduceFrame");
        // With recordReadback the accumulator is copied after this reduce. When addPass also runs
        // in this frame, its last reduce repeats the copy.
        addReducePass(fg,
                      partials,
                      accumId,
                      *reduce,
                      numGroups,
                      numGroups,
                      kSlotFlickerHole,
                      historyValid,
                      recordReadback,
                      "FlickerReduceHole");
    }

    MetricsPass::FlickerRaw MetricsPass::readFlickerRaw() const
    {
        FlickerRaw out;
        if (m_Readback == nullptr)
            return out;
        const auto* mapped =
            static_cast<const float*>(m_Device.Core().MapBuffer(m_Readback, 0, sizeof(float) * 4 * kAccumSlots));
        if (mapped == nullptr)
            return out;
        out.sumFrame = static_cast<double>(mapped[4 * 4 + 0]);
        out.cntFrame = static_cast<double>(mapped[4 * 4 + 3]);
        out.sumHole  = static_cast<double>(mapped[kSlotFlickerHole * 4 + 0]);
        out.cntHole  = static_cast<double>(mapped[kSlotFlickerHole * 4 + 3]);
        m_Device.Core().UnmapBuffer(m_Readback);
        out.valid = true;
        return out;
    }
} // namespace pvw
