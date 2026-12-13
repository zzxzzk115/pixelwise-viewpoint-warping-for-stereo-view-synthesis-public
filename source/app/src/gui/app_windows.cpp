// Dock layout, menu bar with the frame monitor, and the Controls and Stats windows.
#include "gui/app_windows.hpp"

#if defined(VRF_WITH_IMGUI)
#include <algorithm>
#include <chrono>

#include <imgui.h>
#include <imgui_internal.h>

#include "app.hpp"
#include "headset_profiles.hpp"
#include "mode_registry.hpp"
#include "scene_profile.hpp"

namespace pvw
{
    void App::buildDockLayout(ImGuiID dockId, ImVec2 /*workSize*/)
    {
        // Viewport fills the central node; Controls and Stats tab in a right-hand column, with
        // Render Settings below them. Windows are docked by their stable titles.
        ImGuiID       center      = dockId;
        const ImGuiID right       = ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, 0.26f, nullptr, &center);
        ImGuiID       rightTop    = right;
        const ImGuiID rightBottom = ImGui::DockBuilderSplitNode(rightTop, ImGuiDir_Down, 0.45f, nullptr, &rightTop);

        for (const auto& window : m_UiWindows.windows())
        {
            const ImGuiID target = window->name() == "Viewport"        ? center :
                                   window->name() == "Render Settings" ? rightBottom :
                                                                         rightTop;
            ImGui::DockBuilderDockWindow(window->title(), target);
        }
    }

    void App::drawSceneLoad() const
    {
        if (!m_SceneLoad)
            return;
        const SceneLoad&     load     = *m_SceneLoad;
        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Always, ImVec2 {0.5f, 0.5f});
        ImGui::SetNextWindowSize(ImVec2 {ImGui::GetFontSize() * 30.0f, 0.0f});
        ImGui::SetNextWindowViewport(viewport->ID);
        constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoCollapse |
                                            ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                            ImGuiWindowFlags_NoSavedSettings;
        if (ImGui::Begin("Loading scene", nullptr, kFlags))
        {
            ImGui::Text("Scene: %s",
                        m_Options.scene.empty() ? m_Options.sceneProfile.c_str() : m_Options.scene.c_str());
            const auto phase = load.fetch.phase.load(std::memory_order_relaxed);
            if (!load.upload && phase != AssetFetchProgress::Phase::Idle)
            {
                const char*      archive   = load.fetch.archive.load(std::memory_order_relaxed);
                const uint64_t   done      = load.fetch.transfer.bytesDone.load(std::memory_order_relaxed);
                const uint64_t   total     = load.fetch.transfer.bytesTotal.load(std::memory_order_relaxed);
                constexpr double kMegabyte = 1024.0 * 1024.0;
                ImGui::Text("%s %s (%u of %u)",
                            phase == AssetFetchProgress::Phase::Downloading ? "Downloading" : "Extracting",
                            archive != nullptr ? archive : "",
                            load.fetch.archiveIndex.load(std::memory_order_relaxed),
                            load.fetch.archiveCount.load(std::memory_order_relaxed));
                ImGui::ProgressBar(
                    total != 0 ? static_cast<float>(static_cast<double>(done) / static_cast<double>(total)) : 0.0f,
                    ImVec2 {-1.0f, 0.0f},
                    "");
                ImGui::Text(
                    "%.0f of %.0f MB", static_cast<double>(done) / kMegabyte, static_cast<double>(total) / kMegabyte);
                if (const uint32_t attempt = load.fetch.transfer.attempt.load(std::memory_order_relaxed);
                    attempt > 1 && phase == AssetFetchProgress::Phase::Downloading)
                    ImGui::Text("Attempt %u; the transfer continues where it stopped.", attempt);
                ImGui::TextWrapped("The scene is not in the asset directory and is being downloaded. An "
                                   "interrupted download continues the next time the program starts.");
            }
            else if (!load.upload)
            {
                ImGui::Text(
                    "Reading models: %u of %u done", load.partsRead.load(std::memory_order_relaxed), load.partCount);
                // A negative fraction draws the moving bar of a step of unknown length.
                ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), ImVec2 {-1.0f, 0.0f}, "");
                ImGui::TextWrapped("The first run compresses the textures, which can take more than a "
                                   "minute. Later runs read them from a cache.");
            }
            else
            {
                const uint32_t done  = load.upload->texturesUploaded();
                const uint32_t total = load.upload->textureCount();
                ImGui::Text("Uploading textures: %u of %u", done, total);
                ImGui::ProgressBar(
                    total != 0 ? static_cast<float>(done) / static_cast<float>(total) : 1.0f, ImVec2 {-1.0f, 0.0f}, "");
            }
            const double now =
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            ImGui::TextDisabled("%.0f s", now - load.startSeconds);
        }
        ImGui::End();
    }

    void App::drawMenuBar()
    {
        if (!ImGui::BeginMenuBar())
        {
            return;
        }
        if (ImGui::BeginMenu("View"))
        {
            for (const auto& window : m_UiWindows.windows())
            {
                ImGui::MenuItem(window->displayName().c_str(), nullptr, &window->open());
            }
            ImGui::Separator();
            if (ImGui::BeginMenu("Theme"))
            {
                for (int i = 0; i < vrf::ui::kThemeCount; ++i)
                {
                    const auto theme = static_cast<vrf::ui::Theme>(i);
                    if (ImGui::MenuItem(vrf::ui::ThemeName(theme), nullptr, m_Theme == theme))
                    {
                        m_Theme = theme;
                        vrf::ui::ApplyTheme(theme);
                    }
                }
                ImGui::EndMenu();
            }
            if (ImGui::MenuItem("Reset Layout"))
            {
                m_DockHost.resetLayout();
            }
            ImGui::EndMenu();
        }
        // Frame monitor, right-aligned. Under vsync the wall-clock rate equals the refresh rate,
        // so the CPU and GPU times and max(CPU, GPU) as an uncapped estimate are shown next to
        // it. Numeric fields are width-padded so the right-aligned block keeps a constant width.
        const bool vsyncOn = m_Swapchain.PresentMode() == VriPresentMode_Fifo;
        char       stats[224];
        if (m_GpuProfiler.Enabled())
        {
            std::snprintf(stats,
                          sizeof(stats),
                          "%6.1f fps %6.2f ms %-10s | CPU %5.2f  GPU %5.2f | cost %5.2f ms -> %4.0f fps",
                          m_Timings.wall > 0.0 ? 1000.0 / m_Timings.wall : 0.0,
                          m_Timings.wall,
                          vsyncOn ? "[vsync]" : "[uncapped]",
                          m_Timings.cpu,
                          m_Timings.gpu,
                          m_Timings.uncappedMs(),
                          m_Timings.uncappedFps());
        }
        else
        {
            std::snprintf(stats,
                          sizeof(stats),
                          "%6.1f fps %6.2f ms %-10s | CPU %5.2f ms (no GPU timing)",
                          m_Timings.wall > 0.0 ? 1000.0 / m_Timings.wall : 0.0,
                          m_Timings.wall,
                          vsyncOn ? "[vsync]" : "[uncapped]",
                          m_Timings.cpu);
        }
        ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::CalcTextSize(stats).x - 16.0f);
        ImGui::TextUnformatted(stats);
        if (ImGui::IsItemHovered())
        {
            ImGui::BeginTooltip();
            ImGui::Text("wall      %6.2f ms   (%6.1f fps)",
                        m_Timings.wall,
                        m_Timings.wall > 0.0 ? 1000.0 / m_Timings.wall : 0.0);
            ImGui::Separator();
            ImGui::Text("CPU work  %6.2f ms   presentation stalls excluded", m_Timings.cpu);
            ImGui::Text("GPU work  %6.2f ms   %s",
                        m_Timings.gpu,
                        m_GpuProfiler.Enabled() ? "GPU timestamps, delayed by the frames in flight" :
                                                  "unsupported on this device");
            ImGui::Text("acquire   %6.2f ms   blocked waiting for a swapchain image", m_Timings.acquire);
            ImGui::Text("fence     %6.2f ms   blocked on this frame slot's fence", m_Timings.fence);
            ImGui::Text("present   %6.2f ms   blocked in submit + present", m_Timings.present);
            ImGui::TextDisabled("            (the three stalls above are where vsync waits land)");
            ImGui::Separator();
            ImGui::Text(
                "frame cost %5.2f ms  = max(CPU, GPU) -> %4.0f fps", m_Timings.uncappedMs(), m_Timings.uncappedFps());
            ImGui::TextDisabled("%s",
                                vsyncOn ? "vsync on - the wall clock follows the refresh rate." :
                                          "vsync off - the wall clock reflects the frame cost.");
            ImGui::TextDisabled("Toggle under Render Settings > Presentation.");
            ImGui::EndTooltip();
        }
        ImGui::EndMenuBar();
    }

    void ControlsWindow::onDraw(AppContext& context)
    {
        App& app = *m_App;
        if (!ImGui::Begin(title(), &open()))
        {
            ImGui::End();
            return;
        }

        // Mode buttons. The active mode is highlighted; a switch is applied between frames.
        ImGui::SeparatorText("Mode");
        const auto& names = ModeRegistry::instance().names();
        for (size_t i = 0; i < names.size(); ++i)
        {
            const bool active = names[i] == app.m_ModeName;
            if (active)
            {
                ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
            }
            if (ImGui::Button(names[i].c_str()) && !active)
            {
                context.actions->requestMode(names[i]);
            }
            if (active)
            {
                ImGui::PopStyleColor();
            }
            if (i + 1 < names.size())
            {
                ImGui::SameLine();
            }
        }

        // Built-in scene profiles. A change reloads the scene by re-attaching the mode.
        ImGui::SeparatorText("Scene");
        if (!context.sceneOverride.empty())
        {
            ImGui::TextDisabled("--scene %s (set on the command line)", context.sceneOverride.c_str());
        }
        else
        {
            static const char* ids[kSceneProfileCount] {};
            for (size_t i = 0; i < kSceneProfileCount; ++i)
                ids[i] = kSceneProfiles[i].id;
            int current = 0;
            for (int i = 0; i < static_cast<int>(kSceneProfileCount); ++i)
                if (context.sceneProfile == ids[i])
                    current = i;
            if (ImGui::Combo("Profile", &current, ids, static_cast<int>(kSceneProfileCount)))
                context.actions->requestSceneProfile(ids[current]);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Reloads the scene, which takes a moment.\n"
                                  "The shadow camera and the area lights follow --scene-profile at\n"
                                  "startup only; switching here keeps those of the previous scene.");
        }
        // Device: the desktop simulator rig or an OpenXR headset. The buttons are shown only for
        // modes that render through the stereo rig. Startup only probes the runtime
        // (xrCreateInstance has to precede device creation for XR_KHR_vulkan_enable2); the session
        // exists between Enter VR and Exit VR. The heading is drawn for every mode because the
        // headset profile below also sets the render extent of the desktop modes.
        const bool inVr = app.m_Vr.VrActive();
        ImGui::SeparatorText("Device");
        if (app.m_Mode && app.m_Mode->wantsStereo())
        {
            {
                const bool simActive = !inVr;
                if (simActive)
                {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                }
                if (ImGui::Button("Simulator") && !simActive)
                {
                    context.actions->exitVr(); // leaves VR before the next frame
                }
                if (simActive)
                {
                    ImGui::PopStyleColor();
                }
            }
            ImGui::SameLine();
            if (app.m_Vr.VrAvailable())
            {
                if (!inVr)
                {
                    if (ImGui::Button("Enter VR"))
                    {
                        context.actions->enterVr();
                    }
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("%s", app.m_Vr.SystemName().c_str());
                    }
                }
                else
                {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                    const bool wantExit = ImGui::Button("Exit VR");
                    ImGui::PopStyleColor();
                    if (wantExit)
                    {
                        context.actions->requestExitVr(); // graceful; torn down when the session exits
                    }
                }
            }
            else
            {
                ImGui::BeginDisabled();
                ImGui::Button("VR device");
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered())
                {
                    // The tooltip names the reason the button is disabled.
                    ImGui::SetTooltip("%s",
#if !defined(VRF_WITH_OPENXR)
                                      "built without OpenXR (xmake f --vrf_with_openxr=y)"
#else
                                      !app.m_XrProbed ? "--sim: the OpenXR runtime was not probed.\n"
                                                        "Restart without it (the runtime has to be loaded before\n"
                                                        "the graphics device is created)." :
                                                        "no OpenXR runtime"
#endif
                    );
                }
            }
            ImGui::TextDisabled("active: %s", inVr ? "VR headset" : "simulator rig");
        }

        // Headset profile: the per-eye render resolution of the simulator rig and of the desktop
        // modes. A headset uses the extent its runtime recommends, so the combo is disabled in
        // VR. "Match viewport" sets no resolution; a desktop mode then renders at its panel size.
        ImGui::BeginDisabled(inVr);
        int profile = app.m_ResolutionProfile;
        if (ImGui::BeginCombo("Headset profile", kHeadsetProfiles[profile].name))
        {
            for (int i = 0; i < kHeadsetProfileCount; ++i)
            {
                if (ImGui::Selectable(kHeadsetProfiles[i].name, i == profile))
                {
                    context.actions->requestResolution(i); // applied between frames (recreates the rig)
                    auto&       cam   = context.renderSettings.camera;
                    const auto& p     = kHeadsetProfiles[i];
                    cam.pinProjection = p.hasProjection;
                    cam.sourceProfile = p.hasProjection ? i : -1;
                    cam.profileIpdM   = p.defaultIpdM;
                    if (p.hasProjection)
                        cam.projection = p.projection;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        // Report the extent in effect. Under "Match viewport" the rig extent is not used.
        const auto selected = kHeadsetProfiles[app.m_ResolutionProfile].perEye;
        if (selected.width == 0)
        {
            ImGui::TextDisabled("per-eye: viewport");
        }
        else
        {
            // VrDriver::Initialize replaces the rig extent with the runtime's recommended one when
            // a headset was probed, so the extent in effect can differ from the selected profile.
            const auto eye = app.m_Vr.Sim().EyeExtent();
            if (eye.width != selected.width || eye.height != selected.height)
                ImGui::TextDisabled("per-eye: %ux%u (headset native, overrides the profile)", eye.width, eye.height);
            else
                ImGui::TextDisabled("per-eye: %ux%u", eye.width, eye.height);
        }

        {
            const auto& cam = context.renderSettings.camera;
            ImGui::SeparatorText("Projection");
            if (!cam.pinProjection)
            {
                ImGui::TextDisabled("symmetric 60 deg vertical, horizontal from the render aspect");
            }
            else
            {
                const char* eyeNames[2] = {"Left eye", "Right eye"};
                for (int eye = 0; eye < 2; ++eye)
                {
                    const auto& f = cam.projection.eye[eye];
                    ImGui::TextDisabled("%s  H %.3f deg   V %.3f deg",
                                        eyeNames[eye],
                                        glm::degrees(std::atan(f.right) - std::atan(f.left)),
                                        glm::degrees(std::atan(f.up) - std::atan(f.down)));
                }
                if (cam.sourceProfile >= 0)
                {
                    const auto& p = kHeadsetProfiles[cam.sourceProfile];
                    ImGui::TextDisabled("source: %s",
                                        p.confidence == ProfileConfidence::Measured ? "MEASURED" :
                                                                                      "PROVISIONAL (derived)");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("%s", p.source);
                    if (p.defaultIpdM > 0.0f)
                        ImGui::TextDisabled("device IPD %.4f m (reported; --warp-offset is %.4f)",
                                            p.defaultIpdM,
                                            context.renderSettings.warp.offset);
                }
            }
        }

        // Controls of the active mode. The mode draws its own SeparatorText.
        if (app.m_Mode)
        {
            app.m_Mode->onControlsGui(context);
        }

        ImGui::End();
    }

    void StatsWindow::onDraw(AppContext& context)
    {
        App& app = *m_App;
        if (!ImGui::Begin(title(), &open()))
        {
            ImGui::End();
            return;
        }
        const auto& t = app.m_Timings;
        ImGui::Text("wall      %6.2f ms  (%6.1f fps) %s",
                    t.wall,
                    t.wall > 0.0 ? 1000.0 / t.wall : 0.0,
                    app.m_Swapchain.PresentMode() == VriPresentMode_Fifo ? "[vsync]" : "[uncapped]");
        ImGui::Text("CPU work  %6.2f ms", t.cpu);
        // GPU timing (vrf::GpuProfiler). Results lag by frames-in-flight; empty when unsupported.
        if (app.m_GpuProfiler.Enabled())
        {
            ImGui::Text("GPU work  %6.2f ms", t.gpu);
        }
        else
        {
            ImGui::TextDisabled("GPU work    unsupported");
        }
        ImGui::TextDisabled("stalls    %6.2f ms  acquire %5.2f + fence %5.2f + present %5.2f",
                            t.stallsMs(),
                            t.acquire,
                            t.fence,
                            t.present);
        ImGui::Text("frame cost %5.2f ms  -> %4.0f fps", t.uncappedMs(), t.uncappedFps());
        if (app.m_GpuProfiler.Enabled())
        {
            // Per-zone timings are shown as moving averages in View > GPU Profiler.
            ImGui::TextDisabled("per-zone timings -> View > GPU Profiler (%u zones)",
                                static_cast<uint32_t>(app.m_GpuProfiler.Results().size()));
        }
        const auto stats = app.m_TransientResources->getStats();
        ImGui::Text("transient: %7.1f MiB tex, %6.1f KiB buf",
                    static_cast<double>(stats.textures) / (1024.0 * 1024.0),
                    static_cast<double>(stats.buffers) / 1024.0);
        // Peak of the transient textures alive at the same time. The pool total above counts
        // every distinct descriptor a frame used.
        ImGui::Text("  peak live %7.1f MiB tex (%.2fx below pool)",
                    static_cast<double>(stats.texturesPeak) / (1024.0 * 1024.0),
                    stats.texturesPeak > 0 ?
                        static_cast<double>(stats.textures) / static_cast<double>(stats.texturesPeak) :
                        0.0);

        // Current pipeline configuration.
        const RenderSettings& rs = context.renderSettings;
        ImGui::SeparatorText("Pipeline");
        const char* warpModes[] = {"none (both eyes)", "left -> right", "right -> left", "center -> both"};
        ImGui::Text("warp      %s, %s, offset %.3f m",
                    warpModes[std::clamp(static_cast<int>(rs.warp.mode), 0, 3)],
                    warpMethodDesc(rs.warp.method).id,
                    rs.warp.offset);
        if (rs.warp.widerReferenceScale > 0.0f)
            ImGui::Text("reference wider by scale %.2f", rs.warp.widerReferenceScale);
        ImGui::Text("inpaint   pull-push%s", rs.inpaint.depthAware ? ", depth-aware" : " (naive)");

        // Live reconstruction quality (Render Settings > Debug & diagnostics > Live quality).
        const LiveMetrics live = app.m_Mode ? app.m_Mode->liveMetrics() : LiveMetrics {};
        if (live.active || live.metrics.valid)
        {
            ImGui::SeparatorText("Reconstruction quality");
            if (!live.metrics.valid)
            {
                ImGui::TextDisabled("measuring...");
            }
            else
            {
                const ImageMetrics& m = live.metrics;
                if (ImGui::BeginTable("livemetrics", 3, ImGuiTableFlags_SizingStretchProp))
                {
                    ImGui::TableSetupColumn("");
                    ImGui::TableSetupColumn("frame");
                    ImGui::TableSetupColumn("holes");
                    ImGui::TableHeadersRow();
                    const auto row = [](const char* name, const MetricPair& p, const char* fmt) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(name);
                        ImGui::TableNextColumn();
                        ImGui::Text(fmt, p.frame);
                        ImGui::TableNextColumn();
                        ImGui::Text(fmt, p.hole);
                    };
                    row("FLIP", m.flip, "%.4f");
                    row("SSIM", m.ssim, "%.4f");
                    row("PSNR", m.psnr, "%.2f dB");
                    // RMSE in [0,1], the unit MetricsPass works in and the benchmark CSV records.
                    row("RMSE 0-1", m.rmse, "%.4f");
                    // Flicker is a running mean over the sequence; the other rows describe one
                    // sampled frame. Present only with --flicker-csv.
                    if (m.flickerFrames > 0)
                        row("flicker", m.flicker, "%.5f");
                    ImGui::EndTable();
                }
                if (m.flickerFrames > 0)
                    ImGui::TextDisabled("flicker averaged over %llu frame pairs",
                                        static_cast<unsigned long long>(m.flickerFrames));
                ImGui::Text("holes %llu px  (%.2f%% of frame)",
                            static_cast<unsigned long long>(m.holePixels),
                            m.pixels > 0 ? 100.0 * static_cast<double>(m.holePixels) / static_cast<double>(m.pixels) :
                                           0.0);
                if (!live.active)
                    ImGui::TextDisabled("(stopped; last measurement %u frames ago)", live.framesAgo);
                else if (live.framesAgo > 0)
                    ImGui::TextDisabled("%u frames ago", live.framesAgo);
            }
            if (live.active)
            {
                ImGui::TextColored(ImVec4 {1.0f, 0.8f, 0.3f, 1.0f},
                                   "the ground-truth eye is being rendered - timings include it");
            }
        }

        ImGui::End();
    }
} // namespace pvw
#endif // VRF_WITH_IMGUI
