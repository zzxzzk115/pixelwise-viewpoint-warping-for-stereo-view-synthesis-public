#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
namespace pvw
{
    // Warp settings: warp mode and offset, the warping method and its parameters. Hole handling
    // is in the Disocclusion section and hole filling in the Inpaint section.
    void drawWarpSection(RenderSettings& s, const RenderCaps& caps)
    {
        if (!ImGui::CollapsingHeader("Warp", ImGuiTreeNodeFlags_DefaultOpen))
            return;

        ImGui::SeparatorText("Target view");
        const char* warpModes[] = {"None (both eyes)", "Left -> Right", "Right -> Left", "Center -> L/R"};
        int         wm          = static_cast<int>(s.warp.mode);
        if (ImGui::Combo("Warp mode", &wm, warpModes, IM_ARRAYSIZE(warpModes)))
            s.warp.mode = static_cast<WarpMode>(wm);
        ImGui::SliderFloat("Warp offset (m)", &s.warp.offset, -0.5f, 0.5f);
        ImGui::SliderFloat("Wider reference", &s.warp.widerReferenceScale, 0.0f, 1.0f);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Widens the source frustum toward the target view so the warp has\n"
                              "source data past the target's edge; otherwise the image border is\n"
                              "a disocclusion band (the paper's s). The headset and the debug\n"
                              "viewer show the original FOV cropped back out; in VR mode the\n"
                              "Viewport panel of the reference eye shows the whole widened image.");

        ImGui::SeparatorText("Method");
        {
            const auto& current = warpMethodDesc(s.warp.method);
            ImGui::BeginDisabled(!caps.geometryShader);
            if (ImGui::BeginCombo("Warping method", current.label))
            {
                for (size_t i = 0; i < kWarpMethodCount; ++i)
                {
                    const auto& desc = kWarpMethods[i];
                    if (ImGui::Selectable(desc.label, s.warp.method == static_cast<WarpMethod>(i)))
                        s.warp.method = static_cast<WarpMethod>(i);
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("%s", desc.blurb);
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            disabledTooltip(!caps.geometryShader, "Device has no geometry shader support.");
        }

        if (s.warp.method == WarpMethod::Compute)
        {
            ImGui::TextDisabled("hole handling -> Disocclusion");
            int sk = static_cast<int>(s.warp.splatKernel);
            if (ImGui::BeginCombo("Splat kernel", kSplatKernels[sk].label))
            {
                for (size_t i = 0; i < kSplatKernelCount; ++i)
                {
                    if (ImGui::Selectable(kSplatKernels[i].label, sk == static_cast<int>(i)))
                        s.warp.splatKernel = static_cast<SplatKernel>(i);
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Footprint of the forward pass. Single is the paper's method;\n"
                                  "the 2x2 kernel is the depth splatting baseline, which leaves\n"
                                  "fewer gaps and widens silhouettes.");
        }
        else
        {
            ImGui::Checkbox("Adaptive grid", &s.warp.adaptiveGrid);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Divides the grid where the source depth varies and keeps\n"
                                  "cells of up to the grid size elsewhere (a power of two;\n"
                                  "at grid size 1 this is the regular grid).");
            if (s.warp.adaptiveGrid)
            {
                ImGui::SliderFloat("Adaptive tolerance (px)", &s.warp.adaptiveGridTolerance, 0.0f, 4.0f);
                ImGui::Checkbox("Collinearity criterion", &s.warp.adaptiveGridCollinear);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Keeps a cell whole where its pixels form a connected, nearly\n"
                                      "planar surface (Schollmeyer et al. 2017) instead of where its\n"
                                      "depth range is small (Didyk et al. 2010).");
            }
            int gridSize = static_cast<int>(s.warp.gridSize);
            if (ImGui::SliderInt("Grid size", &gridSize, 1, 16))
                s.warp.gridSize = static_cast<uint32_t>(gridSize);

            ImGui::Checkbox("Auto side length threshold", &s.warp.autoSideLen);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Derives the threshold per frame from the rest diagonal\n"
                                  "of a grid cell, using the current grid size and render\n"
                                  "resolution.\n\n"
                                  "The manual value below is a length in NDC, and the length\n"
                                  "it has to exceed changes with both. At or below the cell\n"
                                  "diagonal it classifies every primitive as stretched and\n"
                                  "the warp outputs an empty frame.");
            ImGui::BeginDisabled(s.warp.autoSideLen);
            ImGui::DragFloat("Side length threshold", &s.warp.sideLenThreshold, 0.001f, 0.001f, 5.0f, "%.4f");
            ImGui::EndDisabled();
            if (s.warp.autoSideLen)
                ImGui::TextDisabled("  = %.2f x the cell diagonal (logged when it changes)",
                                    static_cast<double>(kSideLenRestMultiple));
        }

        if (s.warp.mode == WarpMode::CenterToLeftRight)
        {
            ImGui::SeparatorText("Center warp");
            ImGui::SliderFloat("Center Z offset", &s.warp.centerZOffsetFactor, 0.0f, 1.0f);
            ImGui::SliderFloat("Center FOV X scale", &s.warp.centerFovXScale, 0.5f, 2.0f);
            ImGui::SliderFloat("Center FOV Y scale", &s.warp.centerFovYScale, 0.5f, 2.0f);
        }
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
