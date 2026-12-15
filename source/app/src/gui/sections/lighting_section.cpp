#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
#include <algorithm>
#include <string>

#include "light_presets.hpp"

namespace pvw
{
    // Directional light and shadow map, sky, point lights and area lights.
    void drawLightingSection(RenderSettings& s, const RenderCaps& /*caps*/)
    {
        if (!ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen))
            return;

        ImGui::DragFloat3("Direction", &s.lighting.direction.x, 0.01f);
        ImGui::ColorEdit3("Color", &s.lighting.color.x);
        ImGui::SliderFloat("Intensity", &s.lighting.intensity, 0.0f, 32.0f);
        ImGui::Checkbox("Directional shadows", &s.lighting.shadows);
        if (s.lighting.shadows && ImGui::TreeNode("Shadow mapping"))
        {
            ImGui::DragFloat("Left", &s.shadow.left, 0.01f);
            ImGui::DragFloat("Right", &s.shadow.right, 0.01f);
            ImGui::DragFloat("Bottom", &s.shadow.bottom, 0.01f);
            ImGui::DragFloat("Top", &s.shadow.top, 0.01f);
            ImGui::DragFloat("Near##Shadow", &s.shadow.lightNear, 0.01f, 0.001f);
            ImGui::DragFloat("Far##Shadow", &s.shadow.lightFar, 0.01f, 0.01f);
            ImGui::DragFloat("Light distance", &s.shadow.lightDistance, 0.01f, 0.0f);
            ImGui::DragFloat("Depth bias", &s.shadow.depthBias, 0.00005f, 0.0f, 0.02f, "%.5f");
            int mapSize = static_cast<int>(s.shadow.mapSize);
            if (ImGui::InputInt("Map size", &mapSize, 256, 1024))
                s.shadow.mapSize = static_cast<uint32_t>(std::clamp(mapSize, 256, 16384));
            ImGui::TreePop();
        }
        // The environment map is loaded when the mode starts; the switch takes effect at once.
        ImGui::Checkbox("Sky", &s.lighting.environment.enabled);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Draws the distant environment where no geometry is visible, instead of\n"
                              "leaving those pixels black. The scene profile sets the default.");
        if (s.lighting.environment.enabled)
            ImGui::TextDisabled("  %s",
                                s.lighting.environment.mapPath.empty() ? "analytic sky model" :
                                                                         s.lighting.environment.mapPath.c_str());
        if (ImGui::TreeNode("Point lights"))
        {
            ImGui::Checkbox("Enabled##PointLights", &s.lighting.pointLightsEnabled);
            ImGui::BeginDisabled(!s.lighting.pointLightsEnabled);
            ImGui::TextUnformatted("Preset count");
            const uint32_t presets[] = {0u, 8u, 16u, 32u, 128u};
            for (const uint32_t preset : presets)
            {
                if (preset != 0u)
                    ImGui::SameLine();
                const std::string label = std::to_string(preset);
                if (ImGui::Button(label.c_str()))
                    s.lighting.pointLights = makeBenchmarkPointLights(preset);
            }
            int pointCount = static_cast<int>(s.lighting.pointLights.size());
            if (ImGui::SliderInt("Count##PointLights", &pointCount, 0, 128))
                s.lighting.pointLights.resize(static_cast<size_t>(pointCount));
            for (size_t i = 0; i < s.lighting.pointLights.size(); ++i)
            {
                auto&             light = s.lighting.pointLights[i];
                const std::string node  = "Point light " + std::to_string(i);
                if (!ImGui::TreeNode(node.c_str()))
                    continue;
                ImGui::DragFloat3(("Position##" + node).c_str(), &light.position.x, 0.05f);
                ImGui::ColorEdit3(("Color##" + node).c_str(), &light.color.x);
                ImGui::DragFloat(("Intensity##" + node).c_str(), &light.intensity, 0.25f, 0.0f, 10000.0f);
                ImGui::DragFloat(("Radius##" + node).c_str(), &light.radius, 0.1f, 0.001f, 1000.0f);
                ImGui::TreePop();
            }
            ImGui::EndDisabled();
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Area lights"))
        {
            ImGui::Checkbox("Enabled##AreaLights", &s.lighting.areaLightsEnabled);
            ImGui::BeginDisabled(!s.lighting.areaLightsEnabled);
            int areaCount = static_cast<int>(s.lighting.areaLights.size());
            if (ImGui::SliderInt("Count##AreaLights", &areaCount, 0, 32))
                s.lighting.areaLights.resize(static_cast<size_t>(areaCount));
            for (size_t i = 0; i < s.lighting.areaLights.size(); ++i)
            {
                auto&             light = s.lighting.areaLights[i];
                const std::string node  = "Area light " + std::to_string(i);
                if (!ImGui::TreeNode(node.c_str()))
                    continue;
                ImGui::DragFloat3(("Position##" + node).c_str(), &light.position.x, 0.05f);
                ImGui::DragFloat(("Width##" + node).c_str(), &light.width, 0.05f, 0.001f, 1000.0f);
                ImGui::DragFloat(("Height##" + node).c_str(), &light.height, 0.05f, 0.001f, 1000.0f);
                ImGui::SliderFloat(("Rotation Y##" + node).c_str(), &light.rotY, 0.0f, 1.0f);
                ImGui::SliderFloat(("Rotation Z##" + node).c_str(), &light.rotZ, 0.0f, 1.0f);
                ImGui::ColorEdit3(("Color##" + node).c_str(), &light.color.x);
                ImGui::DragFloat(("Intensity##" + node).c_str(), &light.intensity, 0.05f, 0.0f, 10000.0f);
                ImGui::Checkbox(("Two-sided##" + node).c_str(), &light.twoSided);
                ImGui::Checkbox(("Visible emitter##" + node).c_str(), &light.visible);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Hide the emitter surface while retaining its illumination.");
                ImGui::TreePop();
            }
            ImGui::EndDisabled();
            ImGui::TreePop();
        }
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
