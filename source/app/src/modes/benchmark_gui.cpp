/*
 * Panels of the benchmark mode: the two views shown in the Viewport panel and the Benchmark
 * section of the controls (frame counts, resolution, Start/Abort and the results so far).
 */
#include <algorithm>

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif

#include "benchmark_mode.hpp"

namespace pvw
{
    ViewportContent BenchmarkMode::viewportContent()
    {
        if (!m_Core.hasScene())
            return {};
        ViewportContent content;
        content.views.push_back(m_ReferenceView.labeled("Reference (source eye)"));
        content.views.push_back(m_SynthView.labeled("Warped + inpainted"));
        return content;
    }

    void BenchmarkMode::onControlsGui(AppContext& context)
    {
#if defined(VRF_WITH_IMGUI)
        ImGui::SeparatorText("Benchmark");

        // Setup. Disabled while a run is in progress.
        ImGui::BeginDisabled(m_Started && !m_Done);
        int warmup = static_cast<int>(m_WarmupFrames);
        if (ImGui::InputInt("Warmup frames", &warmup))
            m_WarmupFrames =
                std::max(static_cast<uint32_t>(std::max(warmup, 0)), AppContext::kMinBenchmarkWarmupFrames);
        int measure = static_cast<int>(m_MeasureFrames);
        if (ImGui::InputInt("Measured frames", &measure))
            m_MeasureFrames = static_cast<uint32_t>(std::max(measure, 1));
        ImGui::EndDisabled();

        // The resolution is set by the headset profile in the Device section. This reports
        // what it resolves to and, during a run, the resolution the run uses.
        const vrf::Extent2D pending = resolveExtent(context);
        if (m_Started)
            ImGui::Text("resolution: %ux%u (locked)", m_Extent.width, m_Extent.height);
        else
            ImGui::Text("resolution: %ux%u", pending.width, pending.height);
        if (m_HasTrack)
            ImGui::Text("camera: track, %zu keyframes over %u frames (--camera-track)",
                        m_Track.keyframeCount(),
                        m_Track.totalFrames());
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Set by Device > Headset profile (or --render-width/--render-height).\n"
                              "Fixed when the run starts, so every configuration is measured\n"
                              "at the same resolution.");

        if (!m_Started || m_Done)
        {
            if (ImGui::Button(m_Done ? "Run again" : "Start"))
            {
                reset();
                start(context);
            }
        }
        else if (ImGui::Button("Abort"))
        {
            reset();
        }

        ImGui::Separator();
        if (!m_Started && !m_Done)
            ImGui::TextDisabled("ready - %zu configurations, press Start", m_Configs.size());
        else if (!m_Done && !m_Configs.empty())
        {
            ImGui::Text("config %zu/%zu: %s", m_ConfigIndex + 1, m_Configs.size(), m_Configs[m_ConfigIndex].tag);
            ImGui::Text("phase: %u warmup + %u/%u measured", m_WarmupFrames, m_MeasuredFrames, m_MeasureFrames);
        }
        else
            ImGui::Text("complete: %zu configurations", m_Results.size());
        for (const Result& result : m_Results)
            ImGui::Text("%-26s CPU %7.3f ms | GPU %7.3f ms", result.config.tag, result.cpuMs, result.gpuMs);
        ImGui::TextWrapped("CSV: %s", m_OutputPath.c_str());
#endif
    }
} // namespace pvw
