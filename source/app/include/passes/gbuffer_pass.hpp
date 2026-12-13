// Rasterizes the scene into the G-buffer: albedo, normal, emissive, metallic-roughness-AO,
// coat and specular parameters, geometry identifiers (visibility) and depth.
#pragma once

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "scene.hpp"
#include "shader_cache.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    class GBufferPass final : public PassBase<GBufferPass>
    {
        friend class PassBase<GBufferPass>;

    public:
        GBufferPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders} {}
        ~GBufferPass();

        // Fills GBufferData.
        void
        addPass(FrameGraph&, FrameGraphBlackboard&, const Scene&, vrf::Extent2D extent, const DrawFilter& filter = {});

    private:
        struct PipelineKey
        {
            std::vector<vrf::ShaderKeyword> keywords;
            const vrf::GpuVertexLayout*     layout;
            bool                            doubleSided;
        };
        // Hashes every member.
        [[nodiscard]] friend std::size_t hashValue(const PipelineKey& k)
        {
            std::size_t h = 0;
            for (const auto& keyword : k.keywords)
            {
                hashCombine(h, keyword.name);
                hashCombine(h, keyword.value);
            }
            hashCombine(h, k.layout);
            hashCombine(h, k.doubleSided);
            return h;
        }

        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineKey&) const;
        [[nodiscard]] vrf::fg::PassPipeline createAreaLightPipeline() const;

        const ShaderCache&    m_Shaders;
        vrf::fg::PassPipeline m_AreaLightPipeline;
    };
} // namespace pvw
