#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
namespace pvw
{
    // Swapchain present mode.
    void drawPresentationSection(RenderSettings& s, const RenderCaps& /*caps*/)
    {
        if (!ImGui::CollapsingHeader("Presentation"))
            return;

        ImGui::Checkbox("V-Sync", &s.presentation.vsync);
        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("Fifo when on, Immediate when off. Rebuilds the swapchain.\n"
                              "With vsync on, the wall-clock frame rate follows the refresh\n"
                              "rate; turn it off to read the frame cost from the wall clock.\n"
                              "The CPU, GPU and frame-cost figures do not depend on vsync.");
        }
        if (s.presentation.vsync)
        {
            ImGui::TextDisabled("wall-clock fps is capped by the display");
        }
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
