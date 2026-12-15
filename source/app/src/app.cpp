// Application frame loop: run() and the per-frame function that updates the mode, records the
// frame graph and the UI pass, presents, and accumulates the frame timings.
#include "app.hpp"

#include <algorithm>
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
#include "scene_profile.hpp"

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
        std::vector<BatchLine> batch;
        if (!m_Options.batch.empty())
        {
            auto lines = ReadBatch(m_Options.batch);
            if (!lines)
            {
                std::fprintf(stderr, "[pvw] %s\n", lines.error().message.c_str());
                return 1;
            }
            batch         = std::move(*lines);
            m_CommandLine = m_Options.arguments;
            // The application starts with the settings of the first run.
            const auto first =
                std::find_if(batch.begin(), batch.end(), [](const BatchLine& line) { return !line.maskUnion; });
            if (first == batch.end())
            {
                std::fprintf(stderr, "[pvw] batch: %s holds no run\n", m_Options.batch.c_str());
                return 1;
            }
            if (!applyRun(*first))
                return 1;
        }

        if (!init())
        {
            return 1;
        }

        m_LastFrameTime = nowSeconds();
        if (!batch.empty())
            return runBatch(batch);

        // The reason the frame loop ended is logged below.
        static_cast<void>(runFrames());
        if (m_Quit)
            return m_ExitCode;
        if (windowClosed())
            vrf::LogInfo("pvw: exit - window closed");
        else if (m_Mode && !m_Mode->keepRunning())
            vrf::LogInfo("pvw: exit - mode '{}' finished", m_ModeName);

        return 0;
    }

    bool App::runFrames()
    {
        uint32_t frameCount = 0;
        while (!m_Quit && !windowClosed() && (!m_Mode || m_Mode->keepRunning()))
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
                return !m_Quit;
            }
        }
        return false;
    }

    bool App::applyRun(const BatchLine& line)
    {
        std::vector<std::string> words {"pvw"};
        words.insert(words.end(), m_CommandLine.begin(), m_CommandLine.end());
        words.insert(words.end(), line.words.begin(), line.words.end());
        std::vector<char*> argv;
        for (std::string& word : words)
            argv.push_back(word.data());

        SessionOptions session;
        RenderSettings settings;
        if (!applyCli(static_cast<int>(argv.size()), argv.data(), session, settings))
        {
            std::fprintf(stderr, "[pvw] batch: line %u of %s is invalid\n", line.number, m_Options.batch.c_str());
            return false;
        }
        // The runs share the loaded scene and the render targets.
        const char* error = session.maxFrames == 0 ?
                                "a run needs --max-frames" :
                            m_BatchRunApplied && (session.mode != m_Options.mode || session.scene != m_Options.scene ||
                                                  session.sceneProfile != m_Options.sceneProfile ||
                                                  session.renderWidth != m_Options.renderWidth ||
                                                  session.renderHeight != m_Options.renderHeight) ?
                                "the mode, the scene and the render size must be the same in every run" :
                                nullptr;
        if (error != nullptr)
        {
            std::fprintf(stderr, "[pvw] batch: line %u of %s: %s\n", line.number, m_Options.batch.c_str(), error);
            return false;
        }
        m_Options         = std::move(session);
        m_RenderSettings  = std::move(settings);
        m_BatchRunApplied = true;
        return true;
    }

    int App::runBatch(const std::vector<BatchLine>& lines)
    {
        const auto runs = static_cast<uint32_t>(
            std::count_if(lines.begin(), lines.end(), [](const BatchLine& line) { return !line.maskUnion; }));
        uint32_t index = 0;
        for (const BatchLine& line : lines)
        {
            if (line.maskUnion)
            {
                const auto count = WriteMaskUnion(line.words.front(), {line.words.begin() + 1, line.words.end()});
                if (!count)
                {
                    vrf::LogError("pvw: batch: line {}: {}", line.number, count.error().message);
                    return 1;
                }
                vrf::LogInfo("pvw: batch: hole mask union {} ({} hole px)", line.words.front(), *count);
                continue;
            }
            // Each run after the first attaches the mode anew, with the scene still loaded, so
            // that it starts from the state of a separate process.
            if (index > 0)
            {
                if (!applyRun(line))
                    return 1;
                switchMode(m_Options.mode);
            }
            ++index;
            vrf::LogInfo("pvw: batch: run {} of {} (line {})", index, runs, line.number);
            if (!runFrames())
            {
                if (m_Quit)
                    return m_ExitCode;
                vrf::LogError("pvw: batch: run {} ended before --max-frames", index);
                return 1;
            }
        }
        vrf::LogInfo("pvw: exit - batch finished");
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
            for (int pass = 0; pass < 2 && !m_Quit && !windowClosed(); ++pass)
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

        if (m_Window)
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
            // The settings that belong to a scene follow the new profile, and the camera starts
            // at its spawn pose instead of the pose given on the command line.
            if (const SceneProfile* profile = FindSceneProfile(m_Options.sceneProfile); changed && profile)
            {
                static_cast<void>(ApplySceneProfile(*profile, {}, m_RenderSettings));
                m_Options.areaLightProfile = profile->areaLightProfile;
                m_Options.cameraPosition.reset();
                m_Options.cameraYawDeg.reset();
                m_Options.cameraPitchDeg.reset();
            }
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
        if (!m_Options.headless)
            applyPresentMode();

        // Resize. A failed rebuild (minimized window or zero-sized surface) keeps the old swapchain
        // and extent, so this branch runs again next frame. m_ForceSwapchainRebuild covers an
        // out-of-date present, where the extents still agree.
        if (m_Window && (m_ForceSwapchainRebuild || m_Window->Extent() != m_Swapchain.Extent()) &&
            m_Window->Extent().width > 0 && m_Window->Extent().height > 0)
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
        context.windowExtent  = frameExtent();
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
        // With --headless there is no ImGui context; the UI is neither built nor drawn. Otherwise
        // ImGui resources are bound to the current FrameStream slot. Begin() below waits for this
        // slot's fence before its geometry buffers are uploaded again.
        const bool ui    = !m_Options.headless;
        auto&      imgui = m_ImGui[m_Frames.FrameIndex()];
        if (ui)
        {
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
            m_DockHost.begin(
                dockDesc, [this](const ImGuiID dockId, const ImVec2 workSize) { buildDockLayout(dockId, workSize); });
            drawMenuBar();
            m_UiWindows.draw(context);
            if (m_Mode)
                m_Mode->onGui(context);
            else
                drawSceneLoad();
            m_DockHost.end();
            ImGui::Render();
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
        // With --headless the single offscreen target stands in for the swapchain image.
        const auto acquired = m_Options.headless ? decltype(m_Swapchain.Acquire()) {} : m_Swapchain.Acquire();
        sample.acquire      = MillisSince(acquireStart);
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
        if (ui)
        {
            imgui.Upload(ImGui::GetDrawData(), m_Swapchain.Extent());
            imgui.CmdCopy(cmd); // UI geometry staging->device, outside any pass
        }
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
            framebuffer.area = backbuffer.GetExtent();
            framebuffer.colorAttachments.push_back(vrf::fg::AttachmentInfo {
                .target     = &backbuffer,
                .clearValue = preserveSceneColor ?
                                  std::optional<vrf::fg::ClearVariant> {} :
                                  std::optional<vrf::fg::ClearVariant> {glm::vec4 {0.08f, 0.09f, 0.11f, 1.0f}},
            });
            renderContext.framebufferInfo = framebuffer;
            renderContext.BeginRendering();
#if defined(VRF_WITH_IMGUI)
            if (ui)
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

            if (!m_Options.headless)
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
        const bool presented = m_Options.headless || m_Swapchain.Present();
        sample.present       = MillisSince(presentStart);

#if defined(VRF_WITH_IMGUI)
        // After the main window's present: each detached window records, submits and presents
        // itself through the renderer hooks registered by ImGuiBackend.
        if (ui && (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0)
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
            finishFrameDump(m_DumpExtent.width != 0 ? m_DumpExtent : backbuffer.GetExtent());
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
