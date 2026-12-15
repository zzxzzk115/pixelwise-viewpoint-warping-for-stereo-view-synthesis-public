#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
namespace pvw
{
    // Ambient occlusion (HBAO), screen-space reflections, tone mapping and FXAA.
    void drawPostSection(RenderSettings& s, const RenderCaps& /*caps*/)
    {
        if (!ImGui::CollapsingHeader("Post-processing"))
            return;

        ImGui::Checkbox("Ambient occlusion", &s.post.hbao);
        if (s.post.hbao && ImGui::TreeNode("HBAO settings"))
        {
            ImGui::DragFloat("Radius##HBAO", &s.post.hbaoRadius, 0.5f, 0.01f, 1000.0f);
            ImGui::SliderFloat("Bias##HBAO", &s.post.hbaoBias, 0.0f, 1.0f);
            ImGui::DragFloat("Intensity##HBAO", &s.post.hbaoIntensity, 0.05f, 0.0f, 16.0f);
            int maxRadius  = static_cast<int>(s.post.hbaoMaxRadiusPixels);
            int steps      = static_cast<int>(s.post.hbaoStepCount);
            int directions = static_cast<int>(s.post.hbaoDirectionCount);
            if (ImGui::SliderInt("Max radius (px)", &maxRadius, 1, 512))
                s.post.hbaoMaxRadiusPixels = static_cast<uint32_t>(maxRadius);
            if (ImGui::SliderInt("Steps##HBAO", &steps, 1, 16))
                s.post.hbaoStepCount = static_cast<uint32_t>(steps);
            if (ImGui::SliderInt("Directions##HBAO", &directions, 1, 16))
                s.post.hbaoDirectionCount = static_cast<uint32_t>(directions);
            ImGui::TreePop();
        }

        ImGui::Checkbox("Screen-space reflections", &s.post.ssr);
        if (s.post.ssr && ImGui::TreeNode("SSR settings"))
        {
            ImGui::SliderFloat("Reflection factor", &s.post.ssrReflectionFactor, 0.0f, 2.0f);
            int maxSteps = static_cast<int>(s.post.ssrMaxSteps);
            if (ImGui::SliderInt("Max steps##SSR", &maxSteps, 1, 128))
                s.post.ssrMaxSteps = static_cast<uint32_t>(maxSteps);
            int refinement = static_cast<int>(s.post.ssrBinaryRefinement);
            if (ImGui::SliderInt("Binary refinement##SSR", &refinement, 0, 16))
                s.post.ssrBinaryRefinement = static_cast<uint32_t>(refinement);
            ImGui::DragFloat("Stride##SSR", &s.post.ssrStride, 0.01f, 0.001f, 10.0f);
            ImGui::DragFloat("Thickness##SSR", &s.post.ssrThickness, 0.01f, 0.001f, 10.0f);
            ImGui::TreePop();
        }
        ImGui::Checkbox("Tone mapping", &s.post.toneMapping);
        if (s.post.toneMapping)
        {
            int tm = static_cast<int>(s.post.toneMapOperator);
            if (ImGui::BeginCombo("Operator##ToneMap", kToneMapOperators[tm].label))
            {
                for (size_t i = 0; i < kToneMapOperatorCount; ++i)
                {
                    if (ImGui::Selectable(kToneMapOperators[i].label, tm == static_cast<int>(i)))
                        s.post.toneMapOperator = static_cast<ToneMapOperator>(i);
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s\nSelects the tone-mapping curve. Command line:\n"
                                  "--tone-map-operator.",
                                  kToneMapOperators[tm].formula);
        }
        ImGui::Checkbox("FXAA", &s.post.fxaa);
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
