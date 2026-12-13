// Image metrics between a reference image and a test image, computed on the GPU: squared error
// (RMSE, PSNR), SSIM, FLIP, and the temporal change between consecutive frames. Every metric is
// reported over the full frame and over the pixels of the hole mask.
//
// Each metric pass writes one partial sum per 16x16 work group to a buffer, the full-frame
// partials followed by the hole-masked ones. A reduce pass sums one of the two blocks into one
// texel of a 6x1 RGBA32F accumulator, which is copied to a host-readable buffer.

#include "passes/metrics_pass.hpp"
#include "passes/pass_helpers.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"

#include "metrics_pass_internal.hpp"

#include <utility>

#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>

namespace pvw
{
    MetricsPass::~MetricsPass()
    {
        if (m_Readback != nullptr)
        {
            m_Device.Core().DestroyBuffer(m_Readback);
            m_Readback = nullptr;
        }
    }

    bool MetricsPass::ensureAccumulator()
    {
        if (!m_Accum)
        {
            auto created = vrf::fg::Texture::Create(
                m_Device,
                {.extent = {kAccumSlots, 1},
                 .format = VriFormat_RGBA32_SFLOAT,
                 .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_TransferSrc});
            if (!created)
            {
                vrf::LogError("MetricsPass: accumulator: {}", created.error().message);
                return false;
            }
            m_Accum = std::move(*created);
        }
        if (m_Readback == nullptr)
        {
            const VriBufferDesc desc {
                .size           = sizeof(float) * 4 * kAccumSlots, // one RGBA32F texel per slot
                .usage          = VriBufferUsage_TransferDst,
                .memoryLocation = VriMemoryLocation_HostReadback,
            };
            if (!vrf::Succeeded(m_Device.Core().CreateBuffer(m_Device.Handle(), &desc, &m_Readback)))
            {
                vrf::LogError("MetricsPass: readback buffer creation failed");
                m_Readback = nullptr;
                return false;
            }
        }
        return true;
    }

    vrf::Expected<vrf::ResolvedShader> MetricsPass::resolveShader(const PipelineDesc& desc) const
    {
        const char* id = "metrics/image_metrics";
        switch (desc.kind)
        {
            case Kind::Reduce:
                id = "metrics/metrics_reduce";
                break;
            case Kind::FlipPrefilter:
                id = "metrics/flip_prefilter";
                break;
            case Kind::FlipFinal:
                id = "metrics/flip_final";
                break;
            case Kind::Flicker:
                id = "metrics/flicker";
                break;
            case Kind::Metrics:
                break;
        }
        // Only FlipFinal has a keyword. The other shaders have a single variant.
        if (desc.kind == Kind::FlipFinal)
            return m_Shaders.resolve(id, vrf::ShaderStage::Compute, {{"ERROR_MAP", desc.errorMap ? 1u : 0u}});
        return m_Shaders.resolve(id, vrf::ShaderStage::Compute);
    }

    vrf::fg::PassPipeline MetricsPass::createPipeline(const PipelineDesc& desc) const
    {
        auto shader = resolveShader(desc);
        if (!shader)
        {
            vrf::LogError("MetricsPass: {}", shader.error().message);
            return {};
        }
        uint32_t    constantsSize = sizeof(MetricsConstants);
        const char* name          = "ImageMetrics";
        switch (desc.kind)
        {
            case Kind::Reduce:
                constantsSize = sizeof(ReduceConstants);
                name          = "MetricsReduce";
                break;
            case Kind::FlipPrefilter:
                constantsSize = sizeof(FlipConstants);
                name          = "FlipPrefilter";
                break;
            case Kind::FlipFinal:
                constantsSize = sizeof(FlipConstants);
                name          = "FlipFinal";
                break;
            case Kind::Flicker:
                constantsSize = sizeof(FlickerConstants);
                name          = "Flicker";
                break;
            case Kind::Metrics:
                break;
        }
        auto layout = buildLayoutFromReflection(m_Device, name, {&*shader}, VriShaderStage_Compute, constantsSize);
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

    // Sums `count` partials starting at `offset` into accumulator texel `slot`, replacing the texel
    // or, with `accumulate`, adding to it. One work group. With `last`, the accumulator is copied
    // to the readback buffer afterwards.
    void MetricsPass::addReducePass(FrameGraph&                fg,
                                    const FrameGraphResource   partials,
                                    const FrameGraphResource   accumId,
                                    const vrf::ResolvedShader& reduce,
                                    const uint32_t             count,
                                    const uint32_t             offset,
                                    const int32_t              slot,
                                    const bool                 accumulate,
                                    const bool                 last,
                                    const char*                name)
    {
        struct ReduceData
        {
            FrameGraphResource partials {-1};
            FrameGraphResource accum {-1};
        };
        addProfiledPass<ReduceData>(
            fg,
            name,
            [&](FrameGraph::Builder& builder, ReduceData& data) {
                data.partials = builder.read(partials, shaderVar(reduce, "s_Partials"));
                data.accum    = builder.write(accumId, shaderVar(reduce, "t_Accum"));
            },
            [this, count, offset, slot, accumulate, last](const ReduceData&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                const auto& pipeline = getPipeline(PipelineDesc {Kind::Reduce});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);

                const ReduceConstants constants {
                    static_cast<int32_t>(count), slot, static_cast<int32_t>(offset), accumulate ? 1 : 0};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &constants, sizeof(constants));

                const VriDispatchDesc dispatch {.x = 1, .y = 1, .z = 1};
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);

                if (!last)
                    return;
                rc.TransitionTexture(m_Accum,
                                     {VriAccess_CopySourceRead, VriLayout_CopySource, VriPipelineStage_Transfer});
                const VriBufferTextureCopyDesc copy {
                    .texture =
                        {.layerNum = 1, .aspect = VriImageAspect_Color, .width = kAccumSlots, .height = 1, .depth = 1},
                };
                rc.device.Core().CmdReadbackTextureToBuffer(rc.cmd, m_Readback, m_Accum.Handle(), &copy);
            });
    }
} // namespace pvw
