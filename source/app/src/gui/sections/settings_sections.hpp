// Sections of the Render Settings panel, one draw function per pipeline stage. Each function
// draws its own CollapsingHeader.
#pragma once

#include "render_settings.hpp"

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>

namespace pvw
{
    // Declared in the order in which the panel draws them, which follows the pipeline.
    void drawLightingSection(RenderSettings&, const RenderCaps&);
    void drawWarpSection(RenderSettings&, const RenderCaps&);
    void drawDisocclusionSection(RenderSettings&, const RenderCaps&);
    void drawInpaintSection(RenderSettings&, const RenderCaps&);
    void drawPostSection(RenderSettings&, const RenderCaps&);
    void drawPresentationSection(RenderSettings&, const RenderCaps&);
    void drawDebugSection(RenderSettings&, const RenderCaps&);

    // Tooltip that still shows while the item is disabled - the disabled state is exactly when
    // the user needs to know why.
    inline void disabledTooltip(const bool disabled, const char* why)
    {
        if (disabled && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        {
            ImGui::SetTooltip("%s", why);
        }
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
