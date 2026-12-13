/*
 * Application-level ImGui tool windows.
 *
 * ControlsWindow and StatsWindow read App state for display (mode name, VR probe state, frame
 * timings) and are friends of App for that purpose. Changes to the application go through
 * IAppActions (context.actions).
 */
#pragma once

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>

#include <vrf/ui/profiler_panel.hpp>
#include <vrf/ui/resource_panel.hpp>
#include <vrf/ui/ui_window.hpp>

#include "app_context.hpp"
#include "gui/settings_panel.hpp"

namespace pvw
{
    class App;

    // "Controls" window: mode buttons, device and headset-profile selection, and the active
    // mode's own controls.
    class ControlsWindow final : public vrf::ui::UIWindow<AppContext>
    {
    public:
        explicit ControlsWindow(App& app) : vrf::ui::UIWindow<AppContext> {"Controls"}, m_App {&app} {}

        void onDraw(AppContext&) override;

    private:
        App* m_App;
    };

    // "Stats" window: frame timings, transient-memory readout and live metrics.
    class StatsWindow final : public vrf::ui::UIWindow<AppContext>
    {
    public:
        explicit StatsWindow(App& app) : vrf::ui::UIWindow<AppContext> {"Stats"}, m_App {&app} {}

        void onDraw(AppContext&) override;

    private:
        App* m_App;
    };

    // "Render Settings" window: a UIWindow around SettingsPanel.
    class SettingsWindow final : public vrf::ui::UIWindow<AppContext>
    {
    public:
        SettingsWindow() : vrf::ui::UIWindow<AppContext> {"Render Settings"} {}

        void onDraw(AppContext& context) override
        {
            m_Panel.onImGui(title(), context.renderSettings, context.caps, &open());
        }

    private:
        SettingsPanel m_Panel;
    };

    // "GPU Resources" window: the device's allocations and their sizes, below the driver's
    // memory usage and budget.
    class ResourceWindow final : public vrf::ui::UIWindow<AppContext>
    {
    public:
        explicit ResourceWindow(vrf::ui::ResourcePanel& panel) :
            vrf::ui::UIWindow<AppContext> {"GPU Resources"}, m_Panel {&panel}
        {}

        void onDraw(AppContext& context) override
        {
            if (ImGui::Begin(title(), &open()))
            {
                VriVideoMemoryInfo vram {};
                if (context.device.Core().GetVideoMemoryInfo(
                        context.device.Handle(), VriMemoryLocation_Device, &vram) == VriResult_Success &&
                    vram.budget > 0)
                {
                    constexpr double kMb = 1024.0 * 1024.0;
                    ImGui::Text("driver: %.0f / %.0f MB (%.1f %%)",
                                static_cast<double>(vram.usage) / kMb,
                                static_cast<double>(vram.budget) / kMb,
                                100.0 * static_cast<double>(vram.usage) / static_cast<double>(vram.budget));
                    ImGui::Separator();
                }
                m_Panel->Draw();
            }
            ImGui::End();
        }

    private:
        vrf::ui::ResourcePanel* m_Panel;
    };

    // "GPU Profiler" window: draws vrf::ui::ProfilerPanel. The panel is owned by App and fed
    // once per frame, so closing the window does not stop accumulation.
    class ProfilerWindow final : public vrf::ui::UIWindow<AppContext>
    {
    public:
        explicit ProfilerWindow(vrf::ui::ProfilerPanel& panel) :
            vrf::ui::UIWindow<AppContext> {"GPU Profiler"}, m_Panel {&panel}
        {}

        void onDraw(AppContext& context) override
        {
            if (ImGui::Begin(title(), &open()))
            {
                if (!context.gpuProfiler.Enabled())
                {
                    ImGui::TextDisabled("timestamp queries unsupported on this device");
                }
                // Device memory usage against the budget. Above the budget the driver moves
                // device-local allocations to host memory, which distorts pass timings.
                VriVideoMemoryInfo vram {};
                if (context.device.Core().GetVideoMemoryInfo(
                        context.device.Handle(), VriMemoryLocation_Device, &vram) == VriResult_Success &&
                    vram.budget > 0)
                {
                    constexpr double kMb    = 1024.0 * 1024.0;
                    const double     used   = static_cast<double>(vram.usage) / kMb;
                    const double     budget = static_cast<double>(vram.budget) / kMb;
                    const double     pct    = 100.0 * used / budget;
                    const ImVec4     colour = pct >= 100.0 ? ImVec4 {1.0f, 0.35f, 0.35f, 1.0f} :
                                              pct >= 90.0  ? ImVec4 {1.0f, 0.8f, 0.3f, 1.0f} :
                                                             ImVec4 {0.6f, 0.9f, 0.6f, 1.0f};
                    ImGui::TextColored(
                        colour, "VRAM %.0f / %.0f MB  (%.1f %%, %.0f MB free)", used, budget, pct, budget - used);
                    if (pct >= 100.0 && ImGui::IsItemHovered())
                        ImGui::SetTooltip("Over budget: the driver is demoting device-local memory "
                                          "to host. Timings taken here measure eviction, not the "
                                          "pipeline. Lower the resolution or the scene.");
                    ImGui::Separator();
                }
                m_Panel->Draw();
            }
            ImGui::End();
        }

    private:
        vrf::ui::ProfilerPanel* m_Panel;
    };
} // namespace pvw
#endif // VRF_WITH_IMGUI
