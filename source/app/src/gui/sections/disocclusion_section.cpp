#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
namespace pvw
{
    // Settings that decide how holes are handled before inpainting: depth filling (Sec. IV-B),
    // visibility-buffer warping, outlier correction (Sec. IV-D) and the depth and colour
    // thresholds.
    void drawDisocclusionSection(RenderSettings& s, const RenderCaps& /*caps*/)
    {
        if (!ImGui::CollapsingHeader("Disocclusion handling", ImGuiTreeNodeFlags_DefaultOpen))
            return;

        ImGui::SeparatorText("Inputs");
        ImGui::Checkbox("Depth filling", &s.disocclusion.depthFilling);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Fills each hole's depth along the scanline with the farther\n"
                              "bounding depth, which guides the depth-aware pull-push.\n"
                              "Default: on.");

        ImGui::Checkbox("Visibility-buffer warping", &s.disocclusion.visibilityBufferWarping);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Decides sampling and the correction below per entity, using\n"
                              "the source-view geometry IDs, instead of inferring surface\n"
                              "membership from depth differences alone. Depth cannot separate\n"
                              "two objects at similar depth; an entity ID can.\n"
                              "Default: off.");

        ImGui::SeparatorText("Outlier correction");
        ImGui::Checkbox("Repair silhouette depth", &s.disocclusion.repairSilhouetteDepth);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Corrects a background leak using two valid opposing\n"
                              "neighbours on the same surface. Slopes and nearer\n"
                              "foreground are preserved; only the supporting pair is\n"
                              "interpolated.  Default: on.");

        ImGui::SeparatorText("Fallback thresholds");
        ImGui::TextDisabled(s.disocclusion.visibilityBufferWarping ? "secondary signals (entity IDs decide first)" :
                                                                     "primary signals (no visibility buffer)");
        ImGui::DragFloat("Same surface", &s.disocclusion.sameSurfaceThreshold, 0.0005f, 0.0f, 1.0f, "%.4f");
        ImGui::DragFloat("Silhouette", &s.disocclusion.silhouetteThreshold, 0.001f, 0.0f, 1.0f, "%.4f");
        ImGui::DragFloat("Colour sample", &s.disocclusion.colorSampleThreshold, 0.001f, 0.0f, 1.0f, "%.4f");
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
