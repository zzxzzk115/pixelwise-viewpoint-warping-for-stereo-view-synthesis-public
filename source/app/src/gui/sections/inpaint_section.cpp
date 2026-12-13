#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
namespace pvw
{
    // Settings of the pull-push inpainting (Sec. V-D).
    void drawInpaintSection(RenderSettings& s, const RenderCaps& /*caps*/)
    {
        if (!ImGui::CollapsingHeader("Inpaint", ImGuiTreeNodeFlags_DefaultOpen))
            return;

        int grid = static_cast<int>(s.inpaint.gridSize);
        ImGui::TextUnformatted("Pull grid");
        ImGui::SameLine();
        if (ImGui::RadioButton("2", grid == 2))
            s.inpaint.gridSize = 2;
        ImGui::SameLine();
        if (ImGui::RadioButton("4", grid == 4))
            s.inpaint.gridSize = 4;
        ImGui::SameLine();
        if (ImGui::RadioButton("8", grid == 8))
            s.inpaint.gridSize = 8;

        ImGui::Checkbox("Depth aware", &s.inpaint.depthAware);
        ImGui::DragFloat("Depth threshold##pp", &s.inpaint.depthThreshold, 0.001f, 0.0f, 1.0f, "%.4f");
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
