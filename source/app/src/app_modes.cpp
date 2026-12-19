// Mode switching and the asynchronous scene load, the per-frame context handed to modes, the
// resolution profile and the IAppActions requests.
#include "app.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <future>
#include <thread>

#include <vrf/core/log.hpp>

#include "app_time.hpp"
#include "headset_profiles.hpp"
#include "mode_registry.hpp"
#include "stereo_pipeline.hpp"

namespace pvw
{
    AppContext App::makeContext()
    {
        AppContext context {m_Device,
                            m_Frames,
                            *m_TransientResources,
                            m_SamplerCache,
                            m_Samplers,
                            m_Shaders,
                            m_RenderSettings,
                            m_GpuProfiler};
#if defined(VRF_WITH_IMGUI)
        // With --headless the ImGui renderers are not created and no panel is registered.
        if (!m_Options.headless)
            context.imgui = std::span {m_ImGui};
#endif
        context.sharedAssets = &m_SharedAssets;
        context.actions      = this;
        context.graphSerial  = m_GraphSerial;
        // Requires both the device feature and the cooked geometry stage; pipeline creation
        // fails otherwise.
        context.caps.geometryShader = m_Device.Desc()->hasGeometryShader == VRI_TRUE &&
                                      m_Shaders.has("warp/warp_grid", vrf::ShaderStage::Geometry);
        if (m_Options.renderWidth != 0 && m_Options.renderHeight != 0)
            context.renderExtentOverride = {m_Options.renderWidth, m_Options.renderHeight};
        context.benchmarkOutput        = m_Options.benchmarkOutput;
        context.benchmarkWarmupFrames  = m_Options.benchmarkWarmupFrames;
        context.benchmarkMeasureFrames = std::max(m_Options.benchmarkMeasureFrames, 1u);
        context.benchmarkAutoStart     = m_Options.benchmarkRun;
        context.benchmarkAtomics       = m_Options.benchmarkAtomics;
        context.cameraTrack            = m_Options.cameraTrack;
        context.flickerCsv             = m_Options.flickerCsv;
        context.metricsCsv             = m_Options.metricsCsv;
        context.holeMask               = m_Options.holeMask;
        context.renderExtentProfile    = kHeadsetProfiles[m_ResolutionProfile].perEye;
        context.sceneProfile           = m_Options.sceneProfile;
        context.cameraPosition         = m_Options.cameraPosition;
        context.cameraYawDeg           = m_Options.cameraYawDeg;
        context.cameraPitchDeg         = m_Options.cameraPitchDeg;
        context.cameraFovYDeg          = m_Options.cameraFovYDeg;
        context.areaLightProfile       = m_Options.areaLightProfile;
        return context;
    }

    // IAppActions. A failed Enter VR is logged here because the GUI caller cannot handle it.
    void App::enterVr()
    {
        if (auto ok = m_Vr.EnterVr(); !ok)
            vrf::LogError("pvw: Enter VR failed: {}", ok.error().message);
    }
    void App::exitVr() { m_PendingExitVr = true; }
    void App::requestExitVr() { m_Vr.RequestExitVr(); }
    void App::fatal(const std::string& message)
    {
        vrf::LogError("pvw: {}", message);
        m_Quit     = true;
        m_ExitCode = 1;
    }

    void App::switchMode(const std::string& name)
    {
        if (m_Mode)
        {
            AppContext context    = makeContext();
            context.windowExtent  = frameExtent();
            context.sceneOverride = m_Options.scene;
            m_Frames.WaitAll();
            m_Device.WaitIdle();
            m_Mode->onDetach(context);
            m_Mode.reset();
            // The pooled transients of the outgoing mode are not reused by another mode. The
            // device is idle here, so they are released immediately.
            if (m_TransientResources)
                m_TransientResources->purge();
        }
        m_NextMode = ModeRegistry::instance().create(name);
        m_ModeName = name;
        if (!m_NextMode)
            return;

        // The outgoing mode has released its reference, so clearing the shared assets frees the
        // old scene before the new one is read.
        const std::string key = SceneAssetKey(m_Options.scene, m_Options.sceneProfile);
        if (m_NextMode->wantsFreshScene() || !m_SharedAssets.holds(key))
        {
            m_SharedAssets.clear();
            startSceneLoad(key);
        }
        else
        {
            attachMode();
        }
    }

    void App::attachMode()
    {
        AppContext context    = makeContext();
        context.windowExtent  = frameExtent();
        context.sceneOverride = m_Options.scene;
        m_Mode                = std::move(m_NextMode);
        m_Mode->onAttach(context);
        if (m_PendingEnterVr)
        {
            m_PendingEnterVr = false;
            // A session needs a mode that renders through the stereo rig; another mode would leave
            // the headset without frames. A failed session is not fatal; the simulator rig stays
            // active.
            if (!m_Mode->wantsStereo())
                vrf::LogWarning("pvw: --enter-vr ignored - mode '{}' renders to the window only; use --mode vr",
                                m_ModeName);
            else if (!m_Vr.VrAvailable())
                vrf::LogWarning("pvw: --enter-vr ignored - no OpenXR runtime; staying on the simulator rig");
            else if (auto ok = m_Vr.EnterVr(); !ok)
                vrf::LogError("pvw: --enter-vr failed: {} (staying on the simulator rig)", ok.error().message);
        }
        // Keeps the time spent attaching out of the first frame's time step.
        m_LastFrameTime = nowSeconds();
    }

    void App::startSceneLoad(const std::string& key)
    {
        auto parts                = SceneParts(m_Options.scene, m_Options.sceneProfile);
        m_SceneLoad               = std::make_unique<SceneLoad>();
        m_SceneLoad->key          = key;
        m_SceneLoad->partCount    = static_cast<uint32_t>(parts.size());
        m_SceneLoad->startSeconds = nowSeconds();
        // The counter and the fetch state live in *m_SceneLoad, which shutdown() keeps alive until
        // the reader returns.
        m_SceneLoad->source =
            std::async(std::launch::async,
                       [parts     = std::move(parts),
                        partsRead = &m_SceneLoad->partsRead,
                        fetch     = &m_SceneLoad->fetch,
                        options   = AssetFetchOptions {.enabled = m_Options.assetDownload,
                                                       .baseUrl = m_Options.assetUrl}]() -> vrf::Expected<SceneSource> {
                           // An exception must not leave the worker: it would surface in
                           // updateSceneLoad(), outside any handler.
                           try
                           {
                               std::vector<std::string> paths;
                               for (const ScenePart& part : parts)
                                   paths.push_back(part.gltfPath);
                               if (auto fetched = FetchMissingScenes(paths, options, *fetch); !fetched)
                                   return std::unexpected(fetched.error());
                               return Scene::read(parts, partsRead);
                           }
                           catch (const std::exception& e)
                           {
                               return vrf::MakeError(std::string {"scene reader: "} + e.what());
                           }
                       });
    }

    void App::updateSceneLoad()
    {
        if (!m_SceneLoad)
            return;
        SceneLoad& load = *m_SceneLoad;

        const auto fail = [this](const std::string& message) {
            fatal("cannot load scene: " + message);
            m_SceneLoad.reset();
            m_NextMode.reset();
        };

        if (load.source.valid())
        {
            if (load.source.wait_for(std::chrono::seconds {0}) != std::future_status::ready)
            {
                // Nothing to do on this thread; the reader gets the processor time instead of a
                // frame loop running without vertical sync.
                std::this_thread::sleep_for(std::chrono::milliseconds {8});
                return;
            }
            auto source = load.source.get();
            if (!source)
                return fail(source.error().message);
            load.upload.emplace(m_Device, std::move(*source));
            return;
        }

        // Budget per frame for creating GPU resources. A single large texture may exceed it.
        constexpr double kUploadSecondsPerFrame = 0.008;
        const auto       done                   = load.upload->step(kUploadSecondsPerFrame);
        if (!done)
            return fail(done.error().message);
        if (!*done)
            return;

        m_SharedAssets.key   = load.key;
        m_SharedAssets.scene = std::make_shared<Scene>(load.upload->finish());
        vrf::LogInfo("pvw: scene loaded in {:.1f} s", nowSeconds() - load.startSeconds);
        m_SceneLoad.reset();
        attachMode();
    }

    void App::applyResolutionProfile(int index)
    {
        if (index < 0 || index >= kHeadsetProfileCount || index == m_ResolutionProfile)
            return;
        m_ResolutionProfile = index;
        if (kHeadsetProfiles[index].perEye.width == 0)
            return; // Match viewport: the rig is unchanged and modes use the panel size
        // Recreate the simulator rig at the new per-eye resolution.
        vrf::xr::SimStereoRigDesc rigDesc;
        rigDesc.eyeExtent = kHeadsetProfiles[index].perEye;
        if (auto ok = m_Vr.ResizeSim(rigDesc); !ok)
            std::fprintf(stderr, "[pvw] resolution profile: %s\n", ok.error().message.c_str());
        // Every pooled transient is replaced at the new extent. ResizeSim has drained the device,
        // so the old set is released here instead of coexisting with the new one until it
        // expires.
        if (m_TransientResources)
            m_TransientResources->purge();
    }
} // namespace pvw
