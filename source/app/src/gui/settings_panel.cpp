// The Render Settings window: one collapsible section per pipeline stage.
#include "gui/settings_panel.hpp"

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>

#include "sections/settings_sections.hpp"
#endif

namespace pvw
{
    void SettingsPanel::onImGui(const char* title, RenderSettings& s, const RenderCaps& caps, bool* pOpen)
    {
#if defined(VRF_WITH_IMGUI)
        if (!ImGui::Begin(title, pOpen))
        {
            ImGui::End();
            return;
        }

        // One draw function per pipeline stage (gui/sections/), in pipeline order. Each section
        // draws its own CollapsingHeader.
        using SectionFn                        = void (*)(RenderSettings&, const RenderCaps&);
        static constexpr SectionFn kSections[] = {
            &drawLightingSection,
            &drawWarpSection,
            &drawDisocclusionSection,
            &drawInpaintSection,
            &drawPostSection,
            &drawPresentationSection,
            &drawDebugSection,
        };
        for (const auto section : kSections)
            section(s, caps);

        ImGui::End();
#else
        (void)title;
        (void)s;
        (void)caps;
        (void)pOpen;
#endif
    }
} // namespace pvw
