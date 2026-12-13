// PanelTarget: persistent color targets that a mode renders into for the Viewport panel.
#include "gui/panel_target.hpp"

#include <optional>
#include <string>
#include <utility>

#include <vrf/core/log.hpp>

#include "passes/blit_pass.hpp"
#include "texture_io.hpp"

namespace pvw
{
    void PanelTarget::ensure(AppContext& ctx, vrf::Extent2D extent)
    {
        // Age retired targets (ensure runs once per frame per target); free the expired ones,
        // evicting their views from the ImGui descriptor-set cache first.
        for (auto it = m_Retired.begin(); it != m_Retired.end();)
        {
            if (it->framesLeft == 0)
            {
                evictFromImGui(ctx, it->texture);
                it = m_Retired.erase(it);
            }
            else
            {
                --it->framesLeft;
                ++it;
            }
        }

        if (extent.width == 0 || extent.height == 0)
        {
            return;
        }

        // The texture written last frame becomes the displayed one (the UI recorded its view
        // before this call); advance to a slot no in-flight frame can still be sampling.
        m_Write = (m_Write + 1) % static_cast<uint32_t>(m_Textures.size());

        auto& target = m_Textures[m_Write];
        if (target && target.GetExtent().width == extent.width && target.GetExtent().height == extent.height)
        {
            return;
        }
        // The replaced texture is retired, not destroyed: frames in flight and this frame's
        // recorded ImGui draw data may still sample it.
        if (target)
        {
            constexpr uint32_t kRetireFrames = 4; // > frames-in-flight + the ImGui same-frame reference
            m_Retired.push_back({std::move(target), kRetireFrames});
        }
        auto created = vrf::fg::Texture::Create(
            ctx.device,
            {.extent = extent,
             .format = VriFormat_RGBA8_UNORM,
             .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource | VriTextureUsage_TransferSrc});
        target = created ? std::move(*created) : vrf::fg::Texture {};
    }

    void PanelTarget::write(FrameGraph&        fg,
                            BlitPass&          blit,
                            FrameGraphResource source,
                            const char*        name,
                            Overlay            overlay,
                            const bool         gammaCorrection,
                            const glm::vec4    sourceUvRect)
    {
        auto& target = m_Textures[m_Write]; // the write slot ensure() prepared this frame
        if (!target)
        {
            return;
        }
        FrameGraphResource id = vrf::fg::importTexture(fg, name, &target);
        id = blit.addPass(fg, source, id, VriFormat_RGBA8_UNORM, gammaCorrection, std::nullopt, sourceUvRect);

        // Optional overlay drawn over the blitted content: a graphics pass that writes the target
        // as a loaded color attachment, so the frame graph opens the framebuffer and the callback
        // draws directly.
        if (overlay)
        {
            const std::string   overlayName = std::string {name} + ".overlay";
            const vrf::Extent2D ext         = target.GetExtent();
            fg.addCallbackPass(
                overlayName,
                [&](FrameGraph::Builder& builder, auto&) {
                    id =
                        builder.write(id, vrf::fg::Attachment {.index = 0, .imageAspect = vrf::fg::ImageAspect::Color});
                    builder.setSideEffect();
                },
                [overlay, ext](const auto&, FrameGraphPassResources&, void* ctx) {
                    auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                    rc.BeginRendering(); // framegraph populated framebufferInfo from the attachment write
                    overlay(rc, ext);
                    rc.EndRendering();
                });
        }

        // Leave the target in ShaderResource for ImGui to sample after the graph: a read-only
        // side-effect pass whose read performs the transition.
        const std::string passName = std::string {name} + ".sampled";
        fg.addCallbackPass(
            passName,
            [&](FrameGraph::Builder& builder, auto&) {
                builder.read(id,
                             vrf::fg::TextureRead {
                                 .binding     = {.location      = {.set = 0, .binding = 0},
                                                 .pipelineStage = vrf::fg::PipelineStage::FragmentShader},
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });
                builder.setSideEffect();
            },
            [](const auto&, FrameGraphPassResources&, void* ctx) {
                static_cast<vrf::fg::RenderContext*>(ctx)->resourceSet.clear();
            });
    }

    ViewportView PanelTarget::labeled(std::string label)
    {
        auto  onSave  = [this, label] { requestSave(label + ".bmp"); };
        auto& display = displayTexture(); // last frame's completed image
        if (!display)
        {
            return ViewportView {std::move(label), nullptr, {}, std::move(onSave), nullptr};
        }
        return ViewportView {std::move(label), display.SampledView(), display.GetExtent(), std::move(onSave), &display};
    }

    void PanelTarget::processSave(AppContext& ctx)
    {
        auto& display = displayTexture();
        if (m_SavePath.empty() || !display)
        {
            return;
        }
        ctx.frames.WaitAll(); // read back an idle texture, not one still being written
        if (auto saved = saveTextureBmp(ctx.device, display, m_SavePath))
        {
            vrf::LogInfo("saved view: {}", m_SavePath);
        }
        else
        {
            vrf::LogError("save failed ({}): {}", m_SavePath, saved.error().message);
        }
        m_SavePath.clear();
    }
} // namespace pvw
