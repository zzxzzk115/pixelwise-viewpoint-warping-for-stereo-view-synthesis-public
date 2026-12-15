// Application frame loop: run() and the per-frame function that updates the mode, records the
// frame graph and the UI pass, presents, and accumulates the frame timings.
#include "app.hpp"

#include <cctype>
#include <chrono>
#include <cstdio>

#include <fg/FrameGraph.hpp>
#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif
#include <vrf/core/log.hpp>
#include <vrf/core/profiling.hpp>

#include "app_time.hpp"
#include "passes/pass_profiling.hpp"

namespace pvw
{
    namespace
    {
        using FrameClock = std::chrono::steady_clock;

        [[nodiscard]] double MillisSince(const FrameClock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(FrameClock::now() - start).count();
        }

    } // namespace

    int App::run()
    {
        if (!init())
        {
            return 1;
        }

        m_LastFrameTime     = nowSeconds();
        uint32_t frameCount = 0;
        while (!m_Quit && !m_Window->ShouldClose() && (!m_Mode || m_Mode->keepRunning()))
        {
            m_DumpThisFrame = !m_Options.dumpFrame.empty() && m_Options.maxFrames != 0 &&
                              (frameCount + 1 == m_Options.maxFrames ||
                               (m_Options.dumpSequenceStart != 0 && frameCount + 1 >= m_Options.dumpSequenceStart));
            m_DumpFrameIndex = frameCount + 1;
            frame();
            if (!m_FrameCounted)
                continue;
            if (m_Options.maxFrames != 0 && ++frameCount >= m_Options.maxFrames)
            {
                if (!m_Quit && !m_Options.dumpIntermediates.empty())
                    dumpIntermediates();
                vrf::LogInfo("pvw: exit - reached --max-frames {}", m_Options.maxFrames);
                break;
            }
        }
        // Log the reason the frame loop ended.
        if (m_Quit)
            return m_ExitCode;
        if (m_Window->ShouldClose())
            vrf::LogInfo("pvw: exit - window closed");
        else if (m_Mode && !m_Mode->keepRunning())
            vrf::LogInfo("pvw: exit - mode '{}' finished", m_ModeName);

        return 0;
    }

    // Renders further frames at the settings of the final one and writes one panel per image:
    // the error map, then each intermediate view in turn.
    void App::dumpIntermediates()
    {
        struct Image
        {
            const char*      name;
            const char*      label; // part of the panel label
            IntermediateView view;
        };
        const Image images[] = {
            {"flip_error", "error map", IntermediateView::None},
            {"forward_depth", kIntermediateViews[1], IntermediateView::WarpForwardDepth},
            {"filled_depth", kIntermediateViews[2], IntermediateView::WarpFilledDepth},
            {"corrected_depth", kIntermediateViews[3], IntermediateView::WarpCorrectedDepth},
            {"warped", kIntermediateViews[4], IntermediateView::WarpBackward},
            {"warped_holes", kIntermediateViews[5], IntermediateView::WarpBackwardHoles},
            {"hole_mask", "hole mask", IntermediateView::None},
        };
        const IntermediateView previous = m_RenderSettings.debug.intermediateView;
        for (const Image& image : images)
        {
            if (image.view != IntermediateView::None)
                m_RenderSettings.debug.intermediateView = image.view;
            m_ExtraDumpView = image.label;
            m_ExtraDumpPath = m_Options.dumpIntermediates + image.name + ".bmp";
            // The first frame builds the panel, the second is written.
            for (int pass = 0; pass < 2 && !m_Quit && !m_Window->ShouldClose(); ++pass)
            {
                m_DumpThisFrame = pass == 1;
                frame();
            }
        }
        m_DumpThisFrame = false;
        m_ExtraDumpView.clear();
        m_ExtraDumpPath.clear();
        m_RenderSettings.debug.intermediateView = previous;
    }

    void App::frame()
    {
        VRF_ZONE("pvw::frame");

        m_Window->PollEvents();
        // Loading frames are left out of the per-pass statistics and their warmup.
        if (m_Mode)
            accumulatePassZones();

        const auto   frameStart = FrameClock::now();
        FrameTimings sample {};

        const double now = nowSeconds();
        const auto   dt  = static_cast<float>(now - m_LastFrameTime);
        m_LastFrameTime  = now;
        sample.wall      = static_cast<double>(dt) * 1000.0;
        // Wall-time accumulation for the wallFrame row of the pass CSV, after the same warmup
        // (accumulatePassZones has already advanced m_PassCsvFrames for this frame).
        if (m_Mode && !m_Options.passCsv.empty() && m_PassCsvFrames > kPassCsvWarmupFrames)
        {
            m_WallMsSum += sample.wall;
            ++m_WallSamples;
        }

        // Mode and scene requests made while a scene is loading wait until it has finished.
        if (!m_SceneLoad && !m_PendingSceneProfile.empty())
        {
            const bool changed     = m_PendingSceneProfile != m_Options.sceneProfile;
            m_Options.sceneProfile = m_PendingSceneProfile;
            m_PendingSceneProfile.clear();
            // The scene is part of the attach key, so re-attaching the current mode reloads it.
            if (changed && m_PendingMode.empty())
                m_PendingMode = m_ModeName;
        }
        if (!m_SceneLoad && !m_PendingMode.empty())
        {
            switchMode(m_PendingMode);
            m_PendingMode.clear();
        }
        updateSceneLoad();
        m_FrameCounted = m_Mode != nullptr;
        if (!m_Mode)
            m_DumpThisFrame = false;
        if (m_PendingResolution >= 0)
        {
            applyResolutionProfile(m_PendingResolution);
            m_PendingResolution = -1;
        }
        applyPresentMode();

        // Resize. A failed rebuild (minimized window or zero-sized surface) keeps the old swapchain
        // and extent, so this branch runs again next frame. m_ForceSwapchainRebuild covers an
        // out-of-date present, where the extents still agree.
        if ((m_ForceSwapchainRebuild || m_Window->Extent() != m_Swapchain.Extent()) && m_Window->Extent().width > 0 &&
            m_Window->Extent().height > 0)
        {
            m_Frames.WaitAll();
            m_Device.WaitIdle();
            if (!m_Swapchain.Resize(m_Window->Extent()))
            {
                m_FrameCounted = false;
                return; // surface not usable this frame; retry next frame
            }
            m_ForceSwapchainRebuild = false;
            rebuildBackbuffers();
        }

        // ---- context for this frame ------------------------------------------
        ++m_GraphSerial; // incremented before makeContext reads it; values only need to be distinct
        AppContext context    = makeContext();
        context.windowExtent  = m_Window->Extent();
        context.deltaSeconds  = dt;
        context.sceneOverride = m_Options.scene;
        if (m_PendingExitVr)
        {
            m_PendingExitVr = false;
            m_Vr.ExitVr();
        }
        // Poll detects a session that ended on its own; the frame then uses the active rig.
        m_Vr.Poll();
        context.rig         = &m_Vr.ActiveRig();
        context.vrActive    = m_Vr.VrActive();
        context.vrAvailable = m_Vr.VrAvailable();
#if defined(VRF_WITH_IMGUI)
        // Size and input state of the Viewport window from the previous frame's UI pass. Modes
        // render their panel targets at this extent and accept camera input according to the state.
        if (m_ViewportWindow != nullptr)
        {
            context.viewportExtent   = m_ViewportWindow->renderExtent();
            context.viewportInteract = m_ViewportWindow->interacting();
        }
#endif

        if (m_Mode)
            m_Mode->onUpdate(context);
#if defined(VRF_WITH_IMGUI)
        // Bind ImGui resources to the current FrameStream slot. Begin() below waits for this
        // slot's fence before its geometry buffers are uploaded again.
        auto& imgui = m_ImGui[m_Frames.FrameIndex()];
        ImGui::GetIO().Fonts->SetTexID(reinterpret_cast<ImTextureID>(imgui.FontView()));
        m_Window->NewImGuiFrame();
        ImGui::NewFrame();
        // The Viewport window samples the modes' persistent per-view textures, which are filled
        // by onRenderDesktop later this frame. ImGui draws after the graph executes, so the views
        // recorded here are valid by then.
        vrf::ui::DockspaceHost::Desc dockDesc;
        dockDesc.name                = "PvwDockSpace";
        dockDesc.menuBar             = true;
        dockDesc.passthruCentralNode = true; // panel-less modes render straight to the backbuffer
        dockDesc.minPanelWidth       = 350.0f;
        m_DockHost.begin(dockDesc,
                         [this](const ImGuiID dockId, const ImVec2 workSize) { buildDockLayout(dockId, workSize); });
        drawMenuBar();
        m_UiWindows.draw(context);
        if (m_Mode)
            m_Mode->onGui(context);
        else
            drawSceneLoad();
        m_DockHost.end();
        ImGui::Render();
        if (m_DumpThisFrame)
        {
            const auto* drawData = ImGui::GetDrawData();
            std::printf("[pvw] imgui draw data: lists=%d verts=%d display=%.0fx%.0f\n",
                        drawData ? drawData->CmdListsCount : -1,
                        drawData ? drawData->TotalVtxCount : -1,
                        ImGui::GetIO().DisplaySize.x,
                        ImGui::GetIO().DisplaySize.y);
        }
#endif

        // ---- stereo frame (only when the mode renders stereo) -------------------
        std::optional<vrf::xr::StereoFrame> stereoFrame;
        if (m_Mode && m_Mode->wantsStereo() && context.rig)
        {
            auto begun = context.rig->BeginFrame();
            if (begun)
            {
                stereoFrame = *begun;
            }
            // Log only the transition between rendering and not rendering stereo frames.
            const bool rendering = begun && begun->shouldRender;
            if (rendering != m_StereoRendering)
            {
                m_StereoRendering = rendering;
                if (rendering)
                    vrf::LogInfo("pvw: stereo frames resumed");
                else
                    vrf::LogWarning("pvw: stereo frames stopped ({})",
                                    begun ? "rig reports shouldRender=false" : begun.error().message);
            }
        }

        // ---- acquire + record ------------------------------------------------------
        // Acquire is timed separately: with Fifo the driver waits for vsync here, and that wait
        // is excluded from the CPU cost.
        const auto acquireStart = FrameClock::now();
        const auto acquired     = m_Swapchain.Acquire();
        sample.acquire          = MillisSince(acquireStart);
        if (acquired.outOfDate)
        {
            if (stereoFrame)
            {
                context.rig->EndFrame(*stereoFrame); // pair Begin/EndFrame even when skipping
            }
            m_Frames.WaitAll();
            m_Device.WaitIdle();
            // Resize can fail while the surface is unusable (minimized or mid-resize). The old
            // swapchain and extent are kept and the rebuild is retried next frame.
            if (m_Swapchain.Resize(m_Window->Extent()))
            {
                rebuildBackbuffers();
            }
            m_FrameCounted = false; // nothing was rendered
            return;
        }

        // Begin() waits on this slot's fence. Under Fifo the GPU is paced by present, so this
        // wait is also a presentation stall and is excluded from the CPU cost.
        const auto        fenceStart = FrameClock::now();
        VriCommandBuffer* cmd        = m_Frames.Begin();
        sample.fence                 = MillisSince(fenceStart);
        m_GpuProfiler.BeginFrame(cmd, m_Frames.FrameIndex()); // resets pools + resolves prior results (outside a pass)
#if defined(VRF_WITH_IMGUI)
        // Fold the results resolved by BeginFrame into the panel's averages. This runs in the
        // frame loop so the averages stay continuous while the window is closed.
        m_ProfilerPanel.Update(m_GpuProfiler);
        // The resource panel snapshots on its own interval; EnumerateObjects takes the device
        // lock and copies every entry.
        m_ResourcePanel.Update(m_Device, context.deltaSeconds);
#endif
        auto& slotAllocator = m_DescriptorAllocators[m_Frames.FrameIndex()];
        slotAllocator.Reset();
        m_TransientResources->update();

        vrf::fg::RenderContext renderContext {m_Device, cmd, m_Samplers, slotAllocator};

#if defined(VRF_WITH_IMGUI)
        // Begin() has completed the slot's fence wait, so replacing this renderer's geometry
        // cannot race its previous draw.
        imgui.Upload(ImGui::GetDrawData(), m_Swapchain.Extent());
        imgui.CmdCopy(cmd); // UI geometry staging->device, outside any pass
#endif

        auto& backbuffer = m_Backbuffers[acquired.index];
        {
            VRF_GPU_ZONE(m_GpuProfiler, cmd, "scene");
            FrameGraph graph;

            // The tracked layout is reset each frame so that the test below (clear when no pass
            // wrote the backbuffer) is per frame; the persistent backbuffer is left in Present by
            // the previous frame. Undefined discards the old contents, which are cleared or
            // overwritten.
            backbuffer.state  = {VriAccess_None, VriLayout_Undefined, VriPipelineStage_None};
            auto backbufferId = vrf::fg::importTexture(graph, "Backbuffer", &backbuffer);

            if (stereoFrame && stereoFrame->shouldRender)
            {
                auto eyeTargetId = vrf::fg::importTexture(graph, "EyeTarget", stereoFrame->colorTarget);
                m_Mode->onRenderStereo(context, graph, eyeTargetId, *stereoFrame);
            }
            if (m_Mode)
                m_Mode->onRenderDesktop(context, graph, backbufferId);

            graph.compile();
            // The profiler is published only while the graph executes, so addProfiledPass can
            // open a zone per pass (see passes/pass_profiling.hpp).
            setFramePassProfiler(&m_GpuProfiler);
            graph.execute(&renderContext, m_TransientResources.get());
            setFramePassProfiler(nullptr);
        }

        // ---- final UI pass on the backbuffer (clear it if no pass touched it) ------
        {
            VRF_GPU_ZONE(m_GpuProfiler, cmd, "ui");
            // The load operation is chosen before TransitionTexture changes the tracked state.
            // Modes that render only to panels never write the swapchain image in their graph,
            // so it is cleared here.
            const bool preserveSceneColor = backbuffer.state.layout != VriLayout_Undefined;
            renderContext.TransitionTexture(
                backbuffer,
                {VriAccess_ColorAttachmentWrite, VriLayout_ColorAttachment, VriPipelineStage_ColorAttachmentOutput});

            vrf::fg::FramebufferInfo framebuffer;
            framebuffer.area = m_Swapchain.Extent();
            framebuffer.colorAttachments.push_back(vrf::fg::AttachmentInfo {
                .target     = &backbuffer,
                .clearValue = preserveSceneColor ?
                                  std::optional<vrf::fg::ClearVariant> {} :
                                  std::optional<vrf::fg::ClearVariant> {glm::vec4 {0.08f, 0.09f, 0.11f, 1.0f}},
            });
            renderContext.framebufferInfo = framebuffer;
            renderContext.BeginRendering();
#if defined(VRF_WITH_IMGUI)
            imgui.CmdDraw(cmd);
#endif
            renderContext.EndRendering();

            if (m_DumpThisFrame)
            {
                // --dump-view reads back a Viewport panel texture at render resolution. When no
                // panel label matches, the window is dumped and a warning is logged.
                vrf::fg::Texture*  dumpTarget = &backbuffer;
                const bool         extra      = !m_ExtraDumpView.empty();
                const std::string& dumpView   = extra ? m_ExtraDumpView : m_Options.dumpView;
                if (!dumpView.empty() && m_Mode)
                {
                    const auto lower = [](std::string v) {
                        for (char& c : v)
                            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        return v;
                    };
                    const std::string want  = lower(dumpView);
                    bool              found = false;
                    for (const auto& v : m_Mode->viewportContent().views)
                    {
                        if (v.texture != nullptr && *v.texture && lower(v.label).find(want) != std::string::npos)
                        {
                            dumpTarget = v.texture;
                            found      = true;
                            break;
                        }
                    }
                    if (!found && extra)
                        dumpTarget = nullptr; // this method does not produce the panel
                    else if (!found)
                        vrf::LogWarning("pvw: --dump-view '{}' matched no panel; dumping the window",
                                        m_Options.dumpView);
                }
                if (dumpTarget)
                {
                    m_DumpExtent = dumpTarget->GetExtent();
                    recordFrameDump(renderContext, *dumpTarget, cmd);
                }
            }

            renderContext.TransitionTexture(backbuffer,
                                            {VriAccess_None, VriLayout_Present, VriPipelineStage_AllCommands});
        }

        if (stereoFrame && stereoFrame->shouldRender)
        {
            context.rig->PreSubmit(cmd, *stereoFrame);
        }

        m_GpuProfiler.EndFrame(cmd); // resolve queries into the readback buffer (outside a pass)
        const auto presentStart = FrameClock::now();
        m_Frames.Submit();
        const bool presented = m_Swapchain.Present();
        sample.present       = MillisSince(presentStart);

#if defined(VRF_WITH_IMGUI)
        // After the main window's present: each detached window records, submits and presents
        // itself through the renderer hooks registered by ImGuiBackend.
        if ((ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0)
        {
            ImGui::UpdatePlatformWindows();
            ImGui::RenderPlatformWindowsDefault();
        }
#endif
        if (!presented)
        {
            // Out of date or suboptimal at present time, which acquire does not report on all
            // drivers. The resize branch is forced next frame although the window and swapchain
            // extents still agree.
            m_ForceSwapchainRebuild = true;
        }

        if (stereoFrame)
        {
            context.rig->EndFrame(*stereoFrame);
        }

        if (m_DumpThisFrame)
        {
            finishFrameDump(m_DumpExtent.width != 0 ? m_DumpExtent : m_Swapchain.Extent());
        }

        // Frame time minus the presentation stalls: the application's own CPU cost.
        sample.cpu = MillisSince(frameStart) - sample.stallsMs();
        if (sample.cpu < 0.0)
        {
            sample.cpu = 0.0;
        }
        sample.gpu = m_GpuProfiler.Enabled() ? m_GpuProfiler.LastFrameMs() : 0.0;
        m_Timings.accumulate(sample);
    }

    void App::FrameTimings::accumulate(const FrameTimings& s, const double alpha)
    {
        // The first sample seeds the averages; later samples update an exponential moving
        // average.
        if (wall == 0.0)
        {
            *this = s;
            return;
        }
        const auto ema = [alpha](double& dst, const double src) { dst += (src - dst) * alpha; };
        ema(wall, s.wall);
        ema(cpu, s.cpu);
        ema(acquire, s.acquire);
        ema(fence, s.fence);
        ema(present, s.present);
        ema(gpu, s.gpu);
    }
} // namespace pvw
