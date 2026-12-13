// Descriptor layouts derived from, and checked against, the reflection data of the cooked
// shaders. Per-variant reflection requires vshadersystem v1.2.1 or later.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string_view>

#include <glm/glm.hpp>

#include <vrf/fg/render_context.hpp>
#include <vrf/gpu/render_device.hpp>
#include <vrf/gpu/shader_library.hpp>

namespace pvw
{
    // A descriptor-range property reflection does not provide, such as
    // VriDescriptorRange_Comparison.
    struct LayoutOverride
    {
        uint32_t                set {0};
        uint32_t                binding {0};
        VriDescriptorRangeFlags flags {0};

        // Reflected but left out of the layout. Slang reflects the module's global scope, so a
        // resource used by one entry point is reported for every entry point.
        bool unbound {false};
    };

    // Binding location by name from the shader's reflection. A miss logs the existing bindings
    // and returns a location no descriptor occupies, so the error appears at bind time.
    [[nodiscard]] vrf::fg::BindingInfo shaderVar(const vrf::ResolvedShader& shader, std::string_view name);

    // Dispatch size covering `extent` for the variant's [numthreads]; falls back to 8x8x1 and
    // logs when the group size is not reflected.
    [[nodiscard]] VriDispatchDesc
    coverDispatch(const vrf::ResolvedShader& shader, vrf::Extent2D extent, uint32_t z = 1);

    // Derives one layout from the shader variants that share it. Bindings marked `unbound` get
    // no range. The push-constant range uses `layoutStages`, the stage mask of the layout.
    [[nodiscard]] std::shared_ptr<vrf::fg::PipelineLayoutInfo>
    buildLayoutFromReflection(vrf::RenderDevice&                                device,
                              std::string_view                                  passName,
                              std::initializer_list<const vrf::ResolvedShader*> shaders,
                              VriShaderStageFlags                               layoutStages,
                              uint32_t                                          pushConstantSize,
                              std::initializer_list<LayoutOverride>             overrides = {});
} // namespace pvw
