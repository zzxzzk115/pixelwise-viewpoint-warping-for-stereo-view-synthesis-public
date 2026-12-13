/*
 * Color target an interactive mode renders into and the Viewport panel samples through ImGui.
 *
 *   1. The textures are persistent and owned by the mode (ColorAttachment | ShaderResource). They
 *      are imported into the graph, and ImGui samples them after graph.execute().
 *   2. After writing, a side-effect pass leaves the target in the ShaderResource state, so the
 *      sampled view is valid when ImGui draws.
 *   3. The texture being written and the one displayed are different entries of a ring with
 *      frames-in-flight + 1 slots. With two frames in flight two slots are not enough: frame N+2
 *      would overwrite the texture frame N+1 still samples.
 */
#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

#include <glm/vec4.hpp>

#include <vrf/fg/framegraph_import.hpp>

#include "app_context.hpp"
#include "mode.hpp"

namespace pvw
{
    class BlitPass;

    class PanelTarget
    {
    public:
        // Advances the ring, so the texture written last frame becomes the displayed one, and
        // (re)creates the new write texture at `extent`. Call once per frame before write() and
        // after the UI has recorded labeled(). Replaced textures are retired and freed a few
        // frames later, because ImGui draw data and frames in flight may still reference them.
        void ensure(AppContext& ctx, vrf::Extent2D extent);

        // Blits `source` into the target, optionally draws an overlay on top, then appends the
        // pass that leaves the target in the ShaderResource state. `name` must be unique within
        // the frame's graph. The overlay runs in a graphics pass with the RGBA8_UNORM target
        // bound. `sourceUvRect` packs (offset.xy, scale.zw) of the sampled window, as for
        // BlitPass. A widened source view is cropped back to its native window here; at equal
        // angular density that window is a whole number of pixels, so nothing is resampled.
        using Overlay = std::function<void(vrf::fg::RenderContext&, vrf::Extent2D)>;
        void write(FrameGraph&        fg,
                   BlitPass&          blit,
                   FrameGraphResource source,
                   const char*        name,
                   Overlay            overlay         = {},
                   bool               gammaCorrection = true,
                   glm::vec4          sourceUvRect    = {0.0f, 0.0f, 1.0f, 1.0f});

        // A labeled ViewportView whose "Save image" hook queues a save of this target.
        [[nodiscard]] ViewportView labeled(std::string label);

        // Queues a BMP save of the current contents; it runs in the next processSave().
        void requestSave(std::string path) { m_SavePath = std::move(path); }
        // Executes a queued save: waits for frames in flight, reads back and writes the file.
        // Call from a mode's onUpdate, outside frame recording.
        void processSave(AppContext& ctx);

        // Destroys all targets, including retired ones. Call only with the device idle. The
        // views are evicted from the ImGui descriptor-set cache first.
        void reset(AppContext& ctx)
        {
            for (auto& texture : m_Textures)
            {
                evictFromImGui(ctx, texture);
                texture = {};
            }
            for (auto& retired : m_Retired)
            {
                evictFromImGui(ctx, retired.texture);
            }
            m_Retired.clear();
        }

    private:
        struct Retired
        {
            vrf::fg::Texture texture;
            uint32_t         framesLeft;
        };

        // The texture completed last frame. Valid in labeled() and processSave(), which run
        // before this frame's ensure() advances m_Write.
        [[nodiscard]] vrf::fg::Texture& displayTexture() noexcept { return m_Textures[m_Write]; }

        // Evicts a texture's sampled view from the ImGui descriptor-set cache. The cache is
        // keyed by pointer, so a reused address would otherwise bind a destroyed set.
        static void evictFromImGui(AppContext& ctx, vrf::fg::Texture& texture)
        {
#if defined(VRF_WITH_IMGUI)
            if (texture)
            {
                for (auto& imgui : ctx.imgui)
                {
                    imgui.FreeTexture(texture.SampledView());
                }
            }
#else
            (void)ctx;
            (void)texture;
#endif
        }

        // Frames in flight + 1 slots.
        std::array<vrf::fg::Texture, 3> m_Textures;
        uint32_t                        m_Write {0};
        std::vector<Retired>            m_Retired;
        std::string                     m_SavePath;
    };
} // namespace pvw
