/*
 * Services and per-frame state the application hands to the active mode.
 */
#pragma once

#include <memory>
#include <span>
#include <string>

#include <vrf/fg/render_context.hpp>
#include <vrf/fg/transient_resources.hpp>
#include <vrf/gpu/frame_stream.hpp>
#include <vrf/gpu/gpu_profiler.hpp>
#include <vrf/gpu/imgui_backend.hpp>
#include <vrf/gpu/render_device.hpp>
#include <vrf/gpu/sampler_cache.hpp>
#include <vrf/gpu/upload.hpp>
#include <vrf/xr/stereo_rig.hpp>

#include "camera_projection.hpp"
#include "render_settings.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class Scene;

    // GPU upload and framegraph view of one lookup texture. fg::Texture::Borrow does not own the
    // image, so the two are kept together. Move-only, hence held by shared_ptr.
    struct LtcLut
    {
        vrf::GpuTexture  gpu;
        vrf::fg::Texture fg;
    };

    // Scene and LTC lookup tables kept alive across mode switches, so a switch does not reload
    // them. `key` identifies what the contents were built for (scene profile and --scene); a
    // different key reloads, and so does a mode that sets IMode::wantsFreshScene.
    struct SharedAssets
    {
        std::string            key;
        std::shared_ptr<Scene> scene;

        // Either both lookup tables are set or neither.
        std::shared_ptr<LtcLut> ltcMatrix;
        std::shared_ptr<LtcLut> ltcMagnitude;

        [[nodiscard]] bool holds(const std::string& k) const noexcept { return scene && key == k; }
        void               clear()
        {
            key.clear();
            scene.reset();
            ltcMatrix.reset();
            ltcMagnitude.reset();
        }
    };

    // Requests the GUI can make of the application. Implemented by App. Mode, resolution and
    // scene changes tear down GPU state and are therefore applied between frames.
    class IAppActions
    {
    public:
        virtual ~IAppActions() = default;

        virtual void requestMode(const std::string& name) = 0; // applied between frames
        virtual void requestResolution(int profileIndex)  = 0; // applied between frames
        // Applied between frames; reloads the scene by re-attaching the current mode.
        virtual void requestSceneProfile(const std::string& profile) = 0;
        virtual void enterVr()                                       = 0; // immediate; logs on failure
        virtual void exitVr()                                        = 0; // before the next frame
        virtual void requestExitVr()                                 = 0; // graceful
        // A required input (scene, camera track, environment map) could not be read: logs the
        // message, ends the frame loop and makes the process exit with a non-zero code.
        virtual void fatal(const std::string& message) = 0;
    };

    struct AppContext
    {
        vrf::RenderDevice&           device;
        vrf::FrameStream&            frames;
        vrf::fg::TransientResources& transientResources;
        vrf::SamplerCache&           samplerCache;
        vrf::fg::Samplers&           samplers;
        const ShaderCache&           shaders;

        // Render settings (owned by App) and device capabilities.
        RenderSettings&   renderSettings;
        vrf::GpuProfiler& gpuProfiler;
        RenderCaps        caps;

#if defined(VRF_WITH_IMGUI)
        // One ImGui renderer per FrameStream slot. A texture shown through ImGui::Image must be
        // evicted from every renderer before it is destroyed: each descriptor-set cache is keyed
        // by the view pointer.
        std::span<vrf::ImGuiBackend> imgui;
#endif

        // Active stereo rig: the desktop simulator by default, the XrSession while VR is
        // entered.
        vrf::xr::StereoRig* rig {nullptr};
        bool                vrActive {false};
        bool                vrAvailable {false}; // OpenXR runtime and headset found at startup

        vrf::Extent2D windowExtent {};
        float         deltaSeconds {0.0f};

        uint64_t graphSerial {0}; // identifies this frame's FrameGraph (used by ShadowPass)

        // Debounced content size of the Viewport window. Interactive modes render their views
        // at this size. Zero when there is no viewport window; windowExtent is used then.
        vrf::Extent2D viewportExtent {};
        // Fixed per-view render resolution from --render-width/--render-height; zero = unset.
        vrf::Extent2D renderExtentOverride {};
        // Per-eye extent of the selected headset profile; {0,0} = match the viewport.
        vrf::Extent2D renderExtentProfile {};
        // True while the Viewport window owns pointer input (hovered or focused, or a camera
        // drag started inside it). Modes read camera input only then. True without ImGui.
        bool viewportInteract {true};

        // See SharedAssets.
        SharedAssets* sharedAssets {nullptr};

        // See IAppActions.
        IAppActions* actions {nullptr};

        // Debug-mode viewpoint override (--camera-pos, --camera-yaw, --camera-pitch). Empty =
        // the scene spawn.
        std::optional<glm::vec3> cameraPosition;
        std::optional<float>     cameraYawDeg;
        std::optional<float>     cameraPitchDeg;
        std::optional<float>     cameraFovYDeg;    // --camera-fov; empty = 60 degrees
        std::string              areaLightProfile; // --area-light-profile name

        std::string sceneOverride; // --scene CLI value (empty = mode default)
        std::string sceneProfile {"intel-sponza-tree"};
        std::string benchmarkOutput {"benchmark_results.csv"};
        // Lower bound enforced by the CLI and the GUI. The warm-up keeps the device wait of the
        // preceding metric phase out of the first timed frame.
        static constexpr uint32_t kMinBenchmarkWarmupFrames {4};
        uint32_t                  benchmarkWarmupFrames {15};
        uint32_t                  benchmarkMeasureFrames {45};
        // --benchmark-run: start the sweep immediately and exit when it completes. Otherwise
        // benchmark mode waits for its Start button.
        bool benchmarkAutoStart {false};
        // --benchmark-atomics: sweep the forward-pass AtomicVariant values instead of the warp
        // configurations.
        bool benchmarkAtomics {false};
        // --camera-track: keyframed benchmark camera path file; empty = the built-in orbit.
        std::string cameraTrack;
        // --flicker-csv: per-frame flicker CSV path (debug mode); empty = off.
        std::string flickerCsv;
        // --metrics-csv: per-frame image quality CSV path (debug mode); empty = off.
        std::string metricsCsv;
        // --hole-mask: mask BMP of the hole-region metrics (debug mode); empty = the method's own.
        std::string holeMask;
    };

    // Render extent of a desktop mode, in order of precedence: --render-width/--render-height,
    // the headset profile, then `fallback`.
    [[nodiscard]] inline vrf::Extent2D resolveRenderExtent(const AppContext& context, const vrf::Extent2D fallback)
    {
        if (context.renderExtentOverride.width != 0)
            return context.renderExtentOverride;
        if (context.renderExtentProfile.width != 0)
            return context.renderExtentProfile;
        return fallback;
    }

    // The Viewport panel's debounced size when there is one, the window size otherwise.
    [[nodiscard]] inline vrf::Extent2D viewportOrWindow(const AppContext& context)
    {
        if (context.viewportExtent.width != 0 && context.viewportExtent.height != 0)
            return context.viewportExtent;
        return context.windowExtent;
    }
} // namespace pvw
