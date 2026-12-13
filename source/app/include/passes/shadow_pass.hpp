// Directional-light shadow map: scene depth from the light's point of view in a D32 texture the
// deferred lighting pass samples with comparison. Requires uploadShadowBlock() first. The map is
// cached across frames and re-rendered only when the light-space matrix, the resolution, the
// scene or drawScene changes.
#pragma once

#include <fg/Fwd.hpp>

#include <glm/mat4x4.hpp>

#include "pass_base.hpp"
#include "scene.hpp"
#include "shader_cache.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    class ShadowPass final : public PassBase<ShadowPass>
    {
        friend class PassBase<ShadowPass>;

    public:
        ShadowPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders} {}

        // A second call for the same graph (same FrameGraph and `graphSerial`) returns the handle
        // of the first, because importing a texture twice would give readers a handle the
        // writer's barrier does not order against. `filter.cull` must be built from the
        // light-space matrix, not the camera's.
        [[nodiscard]] FrameGraphResource addPass(FrameGraph&,
                                                 FrameGraphBlackboard&,
                                                 const Scene&,
                                                 vrf::Extent2D     resolution,
                                                 const glm::mat4&  lightSpace,
                                                 uint64_t          graphSerial,
                                                 bool              drawScene = true,
                                                 const DrawFilter& filter    = {});

    private:
        // The persistent map and the inputs it was rendered for, followed by the graph it was
        // last imported into.
        vrf::fg::Texture   m_Cached;
        glm::mat4          m_CachedLightSpace {0.0f};
        vrf::Extent2D      m_CachedExtent {};
        const Scene*       m_CachedScene {nullptr};
        bool               m_CachedDrawScene {false};
        bool               m_CachedValid {false};
        const FrameGraph*  m_LastGraph {nullptr};
        uint64_t           m_LastSerial {~0ull};
        FrameGraphResource m_LastHandle {-1};
        struct PipelineKey
        {
            std::vector<vrf::ShaderKeyword> keywords;
            const vrf::GpuVertexLayout*     layout;
            bool                            alphaMasking;
            bool                            doubleSided;
        };
        // Hashes every member, including the vertex layout.
        [[nodiscard]] friend std::size_t hashValue(const PipelineKey& k)
        {
            std::size_t h = 0;
            for (const auto& keyword : k.keywords)
            {
                hashCombine(h, keyword.name);
                hashCombine(h, keyword.value);
            }
            hashCombine(h, k.layout);
            hashCombine(h, k.alphaMasking);
            hashCombine(h, k.doubleSided);
            return h;
        }

        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineKey&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
