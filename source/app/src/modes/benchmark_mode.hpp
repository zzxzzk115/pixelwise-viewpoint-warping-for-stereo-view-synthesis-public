/*
 * Declaration of the benchmark mode; benchmark_mode.cpp describes a run. The member functions are
 * defined in benchmark_mode.cpp (run control), benchmark_frame.cpp (frame graph of a frame),
 * benchmark_report.cpp (CSV files and reports) and benchmark_gui.cpp (panels).
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <glm/vec3.hpp>

#include "passes/metrics_pass.hpp"

#include "camera_track.hpp"
#include "gui/panel_target.hpp"
#include "mode.hpp"
#include "stereo_pipeline.hpp"

namespace pvw
{
    // Settings of a time-warped (reprojected) frame: forward pass, backward pass, pull-push
    // and present, without depth filling and without FXAA. The rendered frame it alternates
    // with keeps the full settings.
    inline void applyTimeWarpReprojectionTrim(RenderSettings& s)
    {
        s.disocclusion.depthFilling = false;
        s.post.fxaa                 = false;
    }

    class BenchmarkMode final : public IMode
    {
    public:
        void onAttach(AppContext& context) override;
        void onDetach(AppContext& context) override;
        void onUpdate(AppContext& context) override;

        // Only a run started with --benchmark-run closes the app when it ends. An interactive
        // run stays open and can be started again.
        [[nodiscard]] bool keepRunning() const override { return !(m_Done && m_AutoStart); }
        // Has the application reload the scene, so a run starts from newly created GPU
        // resources.
        [[nodiscard]] bool wantsFreshScene() const override { return true; }

        void onRenderDesktop(AppContext& context, FrameGraph& fg, FrameGraphResource backbuffer) override;

        ViewportContent viewportContent() override;

        void onControlsGui(AppContext& context) override;

    private:
        // Render resolution, in order of precedence: --render-width/height, the headset profile,
        // the Viewport panel, the window.
        [[nodiscard]] static vrf::Extent2D resolveExtent(const AppContext& context)
        {
            return resolveRenderExtent(context, viewportOrWindow(context));
        }

        void start(const AppContext& context);
        void reset();

        struct Config
        {
            const char* tag;
            // Atomic write variant of the forward pass, for the --benchmark-atomics sweep.
            AtomicVariant atomicVariant {AtomicVariant::Min};
            bool          forceComputeWarp {false};
            // Discards the result of the metric phase. The phase itself still runs.
            bool discardMetrics {false};
            // Renders the target eye instead of warping to it (direct stereo rendering).
            bool nativeStereo {false};
        };
        struct Result
        {
            Config   config {};
            double   cpuMs {0.0};
            double   gpuMs {0.0};
            uint32_t gpuSamples {0};
            // hasMetrics distinguishes a measured zero from no measurement. The CSV leaves the
            // metric columns empty in the second case.
            ImageMetrics metrics {};
            bool         hasMetrics {false};
        };

        void applyConfig(RenderSettings& settings, const Config& config) const
        {
            settings.warp.atomicVariant = config.atomicVariant;
            if (config.forceComputeWarp)
                settings.warp.method = WarpMethod::Compute;
        }

        void writeCsv() const;
        void writeSweepReport() const;
        void writeAtomicsReport() const;
        void checkContention() const;
        void writePassCsv() const;
        void reportSummary() const;

        // The orbit advances by a fixed angle per frame of the configuration (see onUpdate).
        float                  m_OrbitStart {0.0f}; // angle of the spawn pose, set in onAttach
        static constexpr float kOrbitStepPerFrame = 0.005f;

        static constexpr size_t kAtomicReps = 3;

        struct ZoneAccumulator
        {
            double   milliseconds {0.0};
            uint32_t frames {0};
            uint32_t depth {0};
        };

        StereoPipeline                         m_Core;
        std::vector<Config>                    m_Configs;
        std::vector<Result>                    m_Results;
        std::map<std::string, ZoneAccumulator> m_ZoneMs; // current configuration, accumulating
        std::vector<std::pair<std::string, std::map<std::string, ZoneAccumulator>>> m_ZoneResults;
        glm::vec3                                                                   m_OrbitCenter {0.0f};
        float                                                                       m_OrbitRadius {2.0f};
        float                                                                       m_OrbitHeight {0.5f};
        float                                                                       m_OrbitAngle {0.0f};
        CameraTrack                m_Track; // --camera-track; replaces the orbit when loaded
        bool                       m_HasTrack {false};
        float                      m_LastWarpOffset {0.065f};
        std::string                m_OutputPath {"benchmark_results.csv"};
        PanelTarget                m_ReferenceView;
        PanelTarget                m_SynthView;
        std::optional<MetricsPass> m_Metrics;
        Result                     m_Pending {};
        bool                       m_MetricPhase {false};
        uint32_t                   m_MetricFrame {0};
        // Vsync is disabled for the duration of a run and restored afterwards; see onUpdate.
        bool     m_VsyncOverridden {false};
        bool     m_VsyncWasOn {false};
        bool     m_VsyncFailLogged {false};
        size_t   m_ConfigIndex {0};
        uint32_t m_WarmupFrames {15};
        uint32_t m_MeasureFrames {45};
        uint32_t m_PhaseFrame {0};
        uint32_t m_MeasuredFrames {0};
        float    m_CpuSeconds {0.0f};
        double   m_GpuMs {0.0};
        uint32_t m_GpuSamples {0};
        // Render resolution of the run, fixed at start and written to the CSV.
        vrf::Extent2D m_Extent {};
        bool          m_AutoStart {false};    // --benchmark-run: start immediately, exit at the end
        bool          m_AtomicsSweep {false}; // --benchmark-atomics: atomic write variant sweep
        bool          m_Started {false};
        bool          m_WarnedProjectionAspect {false}; // pinned-frustum aspect warning, logged once
        bool          m_WarnedTimeWarpWiderRef {false}; // --time-warp with --wider-reference, once
        bool          m_CsvWritten {false};
        bool          m_Done {false};
    };
} // namespace pvw
