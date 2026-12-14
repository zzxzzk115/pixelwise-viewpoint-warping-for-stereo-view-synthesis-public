// Fullscreen copy of a sampled source into a color target (typically the swapchain backbuffer).
#pragma once

#include <optional>

#include <glm/vec4.hpp>

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class BlitPass final : public PassBase<BlitPass>
    {
        friend class PassBase<BlitPass>;

    public:
        BlitPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders} {}

        // `target` needs ColorAttachment usage; its format keys the pipeline cache. targetLayer
        // selects one layer of an array target (stereo: 0 = left, 1 = right). sourceUvRect packs
        // (offset.xy, scale.zw) of the sampled window; the default is the whole image.
        [[nodiscard]] FrameGraphResource addPass(FrameGraph&,
                                                 FrameGraphResource      source,
                                                 FrameGraphResource      target,
                                                 VriFormat               targetFormat,
                                                 bool                    gammaCorrection = false,
                                                 std::optional<uint32_t> targetLayer     = std::nullopt,
                                                 glm::vec4               sourceUvRect    = {0.0f, 0.0f, 1.0f, 1.0f});

        // Copies `source` into a new texture, for inspecting a resource a later pass overwrites
        // in place. The blit writes alpha 1 unless keepAlpha is set.
        [[nodiscard]] FrameGraphResource
        addSnapshotPass(FrameGraph&, FrameGraphResource source, bool keepAlpha = false);

        // The uv rect and the sampler are a push constant and a descriptor, not cache keys.
        struct PipelineDesc
        {
            VriFormat targetFormat {VriFormat_Unknown};
            bool      gammaCorrection {false};
            bool      keepAlpha {false};
        };
        // Found by ADL from PassBase::getPipeline. Hashes every member.
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, static_cast<uint32_t>(d.targetFormat));
            hashCombine(h, d.gammaCorrection);
            hashCombine(h, d.keepAlpha);
            return h;
        }

    private:
        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
