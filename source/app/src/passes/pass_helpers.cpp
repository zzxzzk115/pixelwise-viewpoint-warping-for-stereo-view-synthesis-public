// Helpers shared by the passes: compute pipeline creation and mip chain length.

#include "passes/pass_helpers.hpp"

#include <algorithm>
#include <cmath>

#include "passes/shader_layout.hpp"

#include <vrf/core/log.hpp>

namespace pvw
{
    vrf::fg::PassPipeline makeComputePipeline(vrf::RenderDevice&                           device,
                                              const vrf::ResolvedShader&                   shader,
                                              std::shared_ptr<vrf::fg::PipelineLayoutInfo> layout)
    {
        if (!layout)
        {
            return {};
        }
        const VriComputePipelineDesc desc {
            .pipelineLayout = layout->handle,
            .shader         = {VriShaderStage_Compute, shader.spirv, shader.spirvSize, shader.entryPoint.c_str()},
        };
        VriPipeline* pipeline = nullptr;
        if (!vrf::Succeeded(device.Core().CreateComputePipeline(device.Handle(), &desc, &pipeline)))
        {
            vrf::LogError("pass: CreateComputePipeline failed");
            return {};
        }
        return vrf::fg::PassPipeline {pipeline, std::move(layout), true};
    }

    uint32_t mipChainLength(const vrf::Extent2D extent)
    {
        return static_cast<uint32_t>(std::floor(std::log2(std::max(extent.width, extent.height)))) + 1;
    }
} // namespace pvw
