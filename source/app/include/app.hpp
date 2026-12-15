/*
 * Application shell: window, device, swapchain, frame loop, mode switching and tool windows.
 *
 * OpenXR is reached only through vrf::xr::VrDriver. The driver is probed before the device is
 * created, because XR_KHR_vulkan_enable2 interposes device creation. It supplies the device's
 * create hooks and hands out the active stereo rig: the XrSession while VR is entered, the
 * desktop simulator otherwise. Modes come from the ModeRegistry and are selected with --mode or
 * from the GUI.
 */
#pragma once

#include <array>
#include <atomic>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <vrf/fg/framegraph_import.hpp>
#include <vrf/gpu/frame_stream.hpp>
#include <vrf/gpu/gpu_profiler.hpp>
#include <vrf/gpu/imgui_backend.hpp>
#include <vrf/gpu/render_device.hpp>
#include <vrf/gpu/swapchain.hpp>
#include <vrf/platform/window.hpp>
#include <vrf/xr/vr_driver.hpp>
#if defined(VRF_WITH_IMGUI)
#include <vrf/ui/dockspace_host.hpp>
#include <vrf/ui/profiler_panel.hpp>
#include <vrf/ui/resource_panel.hpp>
#include <vrf/ui/themes.hpp>
#include <vrf/ui/ui_window.hpp>
#endif

#include "app_context.hpp"
#include "asset_fetch.hpp"
#include "batch.hpp"
#if defined(VRF_WITH_IMGUI)
#include "gui/viewport_window.hpp"
#endif
#include "cli.hpp" // SessionOptions
#include "mode.hpp"
#include "render_settings.hpp"
#include "scene.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class App final : public IAppActions
    {
    public:
        // Both arguments come from applyCli(), so the configuration is validated before any
        // device exists.
        App(SessionOptions session, RenderSettings settings) :
            m_Options {std::move(session)}, m_RenderSettings {std::move(settings)}
        {}
        ~App();

        App(const App&)            = delete;
        App& operator=(const App&) = delete;

        // Returns an exit code.
        [[nodiscard]] int run();

        // IAppActions. The pending requests are applied between frames by frame().
        void requestMode(const std::string& name) override { m_PendingMode = name; }
        void requestResolution(const int profileIndex) override { m_PendingResolution = profileIndex; }
        void requestSceneProfile(const std::string& profile) override { m_PendingSceneProfile = profile; }
        void enterVr() override; // logs on failure
        void exitVr() override;
        void requestExitVr() override;
        void fatal(const std::string& message) override;

    private:
        static constexpr uint32_t kFramesInFlight = 2;
        // Frames discarded before --pass-csv starts accumulating.
        static constexpr uint32_t kPassCsvWarmupFrames = 30;

        [[nodiscard]] bool init();
        void               shutdown();

        void frame();
        // True once the window was closed; never with --headless, which opens none.
        [[nodiscard]] bool windowClosed() const { return m_Window && m_Window->ShouldClose(); }
        // Extent of the frame: the window, or with --headless the render size.
        [[nodiscard]] vrf::Extent2D frameExtent() const;
        // Renders frames until --max-frames is reached, then writes the intermediate images.
        // Returns false when the loop ended for another reason (window closed, mode finished,
        // fatal error).
        [[nodiscard]] bool runFrames();

        // --batch: the runs of the file in turn, in one process. applyRun() parses the arguments
        // of a run on top of those of the command line into m_Options and m_RenderSettings.
        [[nodiscard]] int        runBatch(const std::vector<BatchLine>& lines);
        [[nodiscard]] bool       applyRun(const BatchLine& line);
        std::vector<std::string> m_CommandLine; // arguments of the command line, kept for the runs
        bool                     m_BatchRunApplied {false};

        // Base per-frame context (services + shared settings + device caps); callers fill the
        // per-frame fields (windowExtent, rig, deltaSeconds, ...).
        [[nodiscard]] AppContext makeContext();

        // Detaches the current mode and creates the named one. It is attached at once when the
        // shared scene is the one it needs; otherwise the scene is loaded first, over several
        // frames (updateSceneLoad).
        void switchMode(const std::string& name);
        void attachMode();

        void startSceneLoad(const std::string& key);
        // Advances the scene load by one step and attaches the waiting mode when it finishes.
        void updateSceneLoad();
#if defined(VRF_WITH_IMGUI)
        void drawSceneLoad() const;
#endif

        // Recreate the desktop simulator rig at a headset profile's per-eye resolution.
        void applyResolutionProfile(int index);

#if defined(VRF_WITH_IMGUI)
        // Default dock layout, built when there is no saved layout or after View > Reset Layout.
        void buildDockLayout(ImGuiID dockId, ImVec2 workSize);
        void drawMenuBar(); // View menu and the frame-rate readout
#endif

        void rebuildBackbuffers();
        // Apply RenderSettings::Presentation::vsync by rebuilding the swapchain. Call between
        // frames only: it idles the device and invalidates the borrowed backbuffers.
        void applyPresentMode();

        // Breakdown of a frame's wall-clock time in milliseconds. Under vsync the wall-clock
        // rate equals the refresh rate, so the presentation stalls are timed separately. CPU
        // and GPU work overlap across frames, so the uncapped frame cost is max(cpu, gpu).
        struct FrameTimings
        {
            double wall {0.0};    // frame start to frame start
            double cpu {0.0};     // app CPU work, presentation stalls removed
            double acquire {0.0}; // blocked in Acquire
            double fence {0.0};   // blocked in FrameStream::Begin waiting on this slot's fence
            double present {0.0}; // blocked in Submit + Present
            double gpu {0.0};     // GpuProfiler, lags by frames-in-flight

            [[nodiscard]] double stallsMs() const noexcept { return acquire + fence + present; }

            // Exponential moving average.
            void                 accumulate(const FrameTimings& sample, double alpha = 0.1);
            [[nodiscard]] double uncappedMs() const noexcept { return cpu > gpu ? cpu : gpu; }
            [[nodiscard]] double uncappedFps() const noexcept
            {
                const double ms = uncappedMs();
                return ms > 0.0 ? 1000.0 / ms : 0.0;
            }
        };
        FrameTimings m_Timings {};

        // Frame dump in two steps: record the readback copy into the frame's command buffer,
        // then, after presenting, wait and write the BMP.
        void recordFrameDump(vrf::fg::RenderContext&, vrf::fg::Texture& backbuffer, VriCommandBuffer* cmd);
        void finishFrameDump(vrf::Extent2D);
        // Extent recordFrameDump() copied: the window, or a --dump-view panel at its render
        // resolution.
        vrf::Extent2D m_DumpExtent {};

        SessionOptions m_Options;
        bool           m_Quit {false};
        int            m_ExitCode {0};
        bool           m_XrProbed {false};        // false = no OpenXR runtime was loaded at startup
        bool           m_StereoRendering {false}; // last BeginFrame().shouldRender; logged on change

        // --pass-csv accumulation: pass name -> summed ms + frame count, averaged at shutdown.
        struct ZoneAccum
        {
            double   milliseconds {0.0};
            uint32_t depth {0};
            uint32_t frames {0};
        };
        std::map<std::string, ZoneAccum> m_PassZones;
        uint32_t                         m_PassCsvFrames {0};
        // Whole-frame wall time over the same frames, after the same warm-up.
        double   m_WallMsSum {0.0};
        uint32_t m_WallSamples {0};
        void     accumulatePassZones();
        void     writePassCsv() const;
        bool     m_DumpThisFrame {false};
        uint32_t m_DumpFrameIndex {0}; // 1-based, for sequence file numbering
        // Set while --dump-intermediates writes its images: the panel label and the file of the
        // current one. A label that matches no panel is skipped.
        std::string m_ExtraDumpView;
        std::string m_ExtraDumpPath;
        void        dumpIntermediates();
        // Present reported out-of-date (extents may still agree): rebuild the swapchain next frame.
        bool       m_ForceSwapchainRebuild {false};
        VriBuffer* m_DumpReadback {nullptr};
        // True when the readback source is RGBA-ordered and must be swizzled to BMP's BGRA.
        bool m_DumpSwapRedBlue {false};

        // ---- services (creation order matters) -----------------------------
        std::unique_ptr<vrf::Window> m_Window;
        vrf::RenderDevice            m_Device;
        vrf::Swapchain               m_Swapchain;
        vrf::FrameStream             m_Frames;
        // Owns the OpenXR probe and session and the desktop simulator rig. Declared after the
        // device and frame stream so its GPU resources are destroyed before them.
        vrf::xr::VrDriver                            m_Vr;
        std::vector<vrf::fg::DescriptorAllocator>    m_DescriptorAllocators;
        std::unique_ptr<vrf::fg::TransientResources> m_TransientResources;
        vrf::SamplerCache                            m_SamplerCache;
        vrf::fg::Samplers                            m_Samplers;
        ShaderCache                                  m_Shaders;
        vrf::GpuProfiler                             m_GpuProfiler; // GPU timestamp queries
#if defined(VRF_WITH_IMGUI)
        // One renderer per FrameStream slot. A slot's geometry is overwritten only after
        // Begin() has waited for that slot's previous submission.
        std::array<vrf::ImGuiBackend, kFramesInFlight> m_ImGui;
#endif

        std::vector<vrf::fg::Texture> m_Backbuffers;

        ModePtr     m_Mode;     // null while the scene of m_NextMode is loading
        ModePtr     m_NextMode; // created, and attached once its scene is loaded
        std::string m_ModeName;
        std::string m_PendingMode;         // switch applied between frames
        std::string m_PendingSceneProfile; // scene change applied between frames

        // Scene and LTC lookup tables, kept alive across mode switches. shutdown() clears them
        // explicitly before the device is destroyed.
        SharedAssets m_SharedAssets;

        // A scene on its way into m_SharedAssets. The files are read on a worker thread and the
        // GPU resources are created on this one, a few per frame, so the window stays responsive.
        struct SceneLoad
        {
            std::string           key; // SharedAssets::key of the scene
            uint32_t              partCount {0};
            std::atomic<uint32_t> partsRead {0};
            double                startSeconds {0.0};
            // Valid while the files are being read; `upload` takes over afterwards.
            std::future<vrf::Expected<SceneSource>> source;
            std::optional<SceneUpload>              upload;
            // State of the download that precedes the read when a built-in scene is missing.
            AssetFetchProgress fetch;
        };
        std::unique_ptr<SceneLoad> m_SceneLoad;
        // False for a frame that showed the loading screen; such frames do not count towards
        // --max-frames.
        bool m_FrameCounted {true};
        // exitVr() is applied at the start of the next frame, when no frame holds the rig.
        bool m_PendingExitVr {false};
        // --enter-vr waits for the first mode, so the session is not left without frames while
        // the scene loads.
        bool m_PendingEnterVr {false};

        // Render settings shared by every mode.
        RenderSettings m_RenderSettings;
        int            m_ResolutionProfile {1};  // index into kHeadsetProfiles
        int            m_PendingResolution {-1}; // resolution change applied between frames

#if defined(VRF_WITH_IMGUI)
        // Dockable tool windows. Their visibility is toggled from the View menu.
        vrf::ui::DockspaceHost               m_DockHost;
        vrf::ui::UIWindowManager<AppContext> m_UiWindows;
        ViewportWindow*                      m_ViewportWindow {nullptr};       // owned by m_UiWindows
        vrf::ui::Theme                       m_Theme {vrf::ui::Theme::Unreal}; // View > Theme
        // GPU profiler view. Owned by the application rather than its window, so the moving
        // averages keep accumulating while the window is closed.
        vrf::ui::ProfilerPanel m_ProfilerPanel;
        vrf::ui::ResourcePanel m_ResourcePanel;
#endif

        double   m_LastFrameTime {0.0};
        uint64_t m_GraphSerial {0}; // handed out as AppContext::graphSerial

        // Read access for display (mode name, VR probe state, timings). Changes go through
        // IAppActions.
        friend class ControlsWindow;
        friend class StatsWindow;
    };
} // namespace pvw
