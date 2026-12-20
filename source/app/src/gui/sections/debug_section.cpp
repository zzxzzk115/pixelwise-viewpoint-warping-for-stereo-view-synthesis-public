#include "settings_sections.hpp"

#if defined(VRF_WITH_IMGUI)
#include <algorithm>
#include <cstdio>

namespace pvw
{
    namespace
    {
        // Reason an intermediate view is unavailable under the current settings, or null when
        // it is produced.
        const char* intermediateUnavailable(const IntermediateView view, const RenderSettings& s)
        {
            if (view == IntermediateView::None)
                return nullptr;
            if (s.warp.mode == WarpMode::None)
                return "needs a warp mode other than None";
            if (view == IntermediateView::WarpFilledDepth &&
                (s.warp.method == WarpMethod::Graphics || !s.disocclusion.depthFilling))
                return "needs compute warping with depth filling";
            if (view == IntermediateView::WarpCorrectedDepth &&
                (s.warp.method == WarpMethod::Graphics || !s.disocclusion.depthFilling || !s.inpaint.depthAware))
                return "needs compute warping with depth filling and depth-aware inpainting";
            if (view == IntermediateView::WarpWriteCount && s.warp.method != WarpMethod::Compute)
                return "needs compute warping";
            return nullptr;
        }
    } // namespace

    // Settings that observe the pipeline rather than configure it: the presented intermediate,
    // the live metrics and the headset jitter.
    void drawDebugSection(RenderSettings& s, const RenderCaps& /*caps*/)
    {
        if (!ImGui::CollapsingHeader("Debug & diagnostics"))
            return;

        ImGui::SeparatorText("Presented intermediate");
        {
            const int   current    = static_cast<int>(s.debug.intermediateView);
            const char* currentWhy = intermediateUnavailable(s.debug.intermediateView, s);
            // An unavailable selection is marked in the combo preview as well.
            char preview[128];
            std::snprintf(
                preview, sizeof(preview), currentWhy ? "%s  (unavailable)" : "%s", kIntermediateViews[current]);
            if (ImGui::BeginCombo("Intermediate", preview))
            {
                for (int i = 0; i < IM_ARRAYSIZE(kIntermediateViews); ++i)
                {
                    const char* why = intermediateUnavailable(static_cast<IntermediateView>(i), s);
                    ImGui::BeginDisabled(why != nullptr);
                    if (ImGui::Selectable(kIntermediateViews[i], i == current))
                        s.debug.intermediateView = static_cast<IntermediateView>(i);
                    ImGui::EndDisabled();
                    disabledTooltip(why != nullptr, why != nullptr ? why : "");
                }
                ImGui::EndCombo();
            }
            disabledTooltip(currentWhy != nullptr, currentWhy != nullptr ? currentWhy : "");
        }

        ImGui::SeparatorText("Live quality");
        ImGui::Checkbox("Score against ground truth", &s.debug.liveMetrics);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Renders the target eye directly and scores the synthesized eye\n"
                              "against it: RMSE, PSNR, SSIM and FLIP over the whole frame and over\n"
                              "the disocclusion mask, shown in the Stats panel.\n\n"
                              "One frame in every interval pays for the extra eye render and\n"
                              "the metric passes, so timings taken while this is on include\n"
                              "that cost.");
        ImGui::BeginDisabled(!s.debug.liveMetrics);
        int interval = static_cast<int>(s.debug.liveMetricsInterval);
        if (ImGui::SliderInt("Sample every N frames", &interval, 5, 240))
            s.debug.liveMetricsInterval = static_cast<uint32_t>(std::max(interval, 5));
        ImGui::Checkbox("Error map panel", &s.debug.errorMapView);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Per-pixel FLIP error with the magma colour map over the full frame,\n"
                              "in its own viewport panel, refreshed at each sample.\n"
                              "Headless: --error-map with --dump-view Error.");
        ImGui::EndDisabled();
        // The readout is in the Stats panel, next to the frame timings.
        if (s.debug.liveMetrics)
            ImGui::TextDisabled("  -> Stats panel, \"Reconstruction quality\"");

        ImGui::SeparatorText("Head motion");
        ImGui::Checkbox("Headset jitter", &s.warp.headsetJitter);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Small motion of the whole headset: the head pose is jittered and\n"
                              "both eyes are derived from it.");
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
