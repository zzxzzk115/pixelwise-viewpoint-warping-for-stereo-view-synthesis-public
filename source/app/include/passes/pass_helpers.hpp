// Pipeline-construction helpers shared by the passes.
#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include <vrf/fg/render_context.hpp>
#include <vrf/gpu/render_device.hpp>
#include <vrf/gpu/shader_library.hpp>

namespace pvw
{
    // Format of the warped color buffer, shared by all warp methods.
    inline constexpr VriFormat kWarpedFormat = VriFormat_RGBA16_SFLOAT;

    [[nodiscard]] vrf::fg::PassPipeline
    makeComputePipeline(vrf::RenderDevice&, const vrf::ResolvedShader&, std::shared_ptr<vrf::fg::PipelineLayoutInfo>);

    // Number of mip levels a full pyramid over `extent` would have.
    [[nodiscard]] uint32_t mipChainLength(vrf::Extent2D extent);
} // namespace pvw
