/*
 * Benchmark mode. Plays a camera track (or an orbit) once per configuration, times the frame on
 * the CPU and every pass on the GPU, and writes a CSV, a per-pass CSV and a short report.
 *
 * The default configurations are direct stereo rendering, warping with pull-push inpainting,
 * and direct stereo rendering again. --benchmark-atomics replaces them with a sweep over the
 * atomic write variants of the forward pass (supplementary Sec. 5).
 *
 * A run starts when Start is pressed, or immediately with --benchmark-run. The render resolution
 * is fixed when the run starts and recorded in the CSV, so every configuration is measured at
 * the same resolution.
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>

#include <glm/gtc/matrix_transform.hpp>
#include <vrf/core/log.hpp>

#include "benchmark_mode.hpp"
#include "mode_registry.hpp"
#include "scene_spawn.hpp"

namespace pvw
{
    void BenchmarkMode::onAttach(AppContext& context)
    {
        m_Metrics.emplace(context.device, context.shaders);
        if (!m_Core.attach(context, context.sceneOverride))
            return;

        const glm::vec3 boundsMin = m_Core.scene().boundsMin();
        const glm::vec3 boundsMax = m_Core.scene().boundsMax();
        const glm::vec3 center    = (boundsMin + boundsMax) * 0.5f;
        const float     radius    = glm::length(boundsMax - boundsMin) * 0.5f;

        // The orbit is anchored on the scene's curated spawn pose, which debug and vr modes
        // also use. Frame 0 is the spawn pose: the angle, radius and height below invert the
        // eye formula in onRenderDesktop. Scenes without a curated spawn orbit the center of
        // their bounds.
        const SceneProfile* profile = FindSceneProfile(context.sceneProfile);
        const bool          curated = context.sceneOverride.empty() && profile != nullptr && profile->curatedSpawn;
        if (curated)
        {
            const SceneSpawn spawn = SpawnFor(context.sceneOverride, context.sceneProfile, boundsMin, boundsMax);
            const glm::vec3  d     = spawn.eye - spawn.target;
            m_OrbitCenter          = spawn.target;
            m_OrbitRadius          = glm::max(glm::length(glm::vec2 {d.x, d.z}), 0.5f);
            m_OrbitHeight          = d.y;
            m_OrbitStart           = std::atan2(d.z, d.x);
        }
        else
        {
            m_OrbitCenter = center;
            m_OrbitRadius = glm::max(radius * 0.35f, 0.5f);
            m_OrbitHeight = radius * 0.15f;
            m_OrbitStart  = 0.0f;
        }
        m_WarmupFrames   = context.benchmarkWarmupFrames;
        m_MeasureFrames  = std::max(context.benchmarkMeasureFrames, 1u);
        m_OutputPath     = context.benchmarkOutput;
        m_LastWarpOffset = context.renderSettings.warp.offset;
        m_AutoStart      = context.benchmarkAutoStart;

        // A camera track replaces the orbit. It is indexed by frame as well, so every
        // configuration follows the same sequence of viewpoints.
        if (!context.cameraTrack.empty())
        {
            std::string trackError;
            m_HasTrack = m_Track.load(context.cameraTrack, trackError);
            if (!m_HasTrack)
            {
                if (context.actions)
                    context.actions->fatal(trackError);
                return;
            }
            const uint32_t perConfig = m_WarmupFrames + m_MeasureFrames;
            if (m_HasTrack && m_Track.totalFrames() < perConfig)
                vrf::LogWarning("benchmark: camera track covers {} frames but each configuration "
                                "runs {}; the remaining frames hold the final pose",
                                m_Track.totalFrames(),
                                perConfig);
        }

        // Configurations, in run order. The native-stereo configurations render the target
        // eye instead of warping to it and are the reference for the speedups. The same
        // configuration runs first and last; the difference between the two measures the
        // drift over the run.
        m_Configs = {
            {.tag = "native-stereo", .discardMetrics = true, .nativeStereo = true},
            {.tag = "pullpush"},
            {.tag = "native-stereo-end", .discardMetrics = true, .nativeStereo = true},
        };

        // --benchmark-atomics replaces the configurations with the atomic write variants of
        // the forward pass (supplementary Sec. 5): global atomic minimum and direct store,
        // kAtomicReps repetitions each, interleaved in one process. A direct store does not
        // resolve visibility, so the metrics of those configurations are discarded. The
        // metric phase still runs for every configuration, so that each one is preceded by
        // the same untimed work.
        if (context.benchmarkAtomics)
        {
            m_AtomicsSweep = true;
            m_Configs.clear();
            static constexpr const char* kTags[kAtomicReps][kAtomicVariantCount] = {
                {"atomic-min-r1", "atomic-store-r1"},
                {"atomic-min-r2", "atomic-store-r2"},
                {"atomic-min-r3", "atomic-store-r3"},
            };
            for (size_t rep = 0; rep < kAtomicReps; ++rep)
                for (size_t v = 0; v < kAtomicVariantCount; ++v)
                {
                    const auto variant = static_cast<AtomicVariant>(v);
                    m_Configs.push_back({.tag              = kTags[rep][v],
                                         .atomicVariant    = variant,
                                         .forceComputeWarp = true,
                                         .discardMetrics   = variant != AtomicVariant::Min});
                }
        }
    }

    void BenchmarkMode::onDetach(AppContext& context)
    {
        // Restore the vsync setting when the mode is left during a run.
        if (m_VsyncOverridden)
        {
            context.renderSettings.presentation.vsync = m_VsyncWasOn;
            m_VsyncOverridden                         = false;
        }
        // A completed run has written its results; a partial run is written here.
        if (!m_Results.empty() && !m_CsvWritten)
        {
            writeCsv();
            reportSummary();
        }
        m_Core.detach(context);
    }

    void BenchmarkMode::onUpdate(AppContext& context)
    {
        // Auto-start on the first update: the resolution profile and the viewport extent are
        // known only after the app has laid out a frame.
        if (m_AutoStart && !m_Started && !m_Done && !m_Configs.empty())
            start(context);

        // Vsync is disabled for the duration of a run and restored afterwards. Under Fifo the
        // GPU idles until the vertical blank and can drop to a lower power state, which
        // distorts the pass timings.
        if (m_Started && !m_Done)
        {
            if (!m_VsyncOverridden && context.renderSettings.presentation.vsync)
            {
                m_VsyncWasOn                              = true;
                m_VsyncOverridden                         = true;
                context.renderSettings.presentation.vsync = false;
                vrf::LogWarning("benchmark: disabling vsync for the run; under Fifo the GPU "
                                "idles until the vertical blank and the timings are distorted");
            }
            // App::applyPresentMode re-enables the setting when Immediate is unsupported on
            // this surface. Logged once per run.
            else if (m_VsyncOverridden && context.renderSettings.presentation.vsync &&
                     !std::exchange(m_VsyncFailLogged, true))
            {
                vrf::LogError("benchmark: vsync could not be disabled on this surface; the "
                              "timings of this run are not representative");
            }
        }
        else if (m_VsyncOverridden)
        {
            context.renderSettings.presentation.vsync = m_VsyncWasOn;
            m_VsyncOverridden                         = false;
        }

        if (!m_Started || m_Done || m_Configs.empty())
            return;

        // The camera pose is a function of the frame index within the configuration, so every
        // configuration is measured over the same sequence of viewpoints.
        //
        // Quality is measured on separate frames after the timed ones, which keeps the metric
        // passes out of cpu_ms and gpu_ms. m_PhaseFrame does not advance during those frames,
        // so every configuration is scored at the same viewpoint.
        if (m_MetricPhase)
        {
            // The first metric frame records the passes; they have been submitted by the next
            // update. These frames are not timed, so waiting for the GPU is acceptable.
            if (m_MetricFrame++ >= 1)
            {
                context.device.WaitIdle();
                const ImageMetrics metrics = m_Metrics ? m_Metrics->read() : ImageMetrics {};
                // The metrics are read for every configuration and kept only where the output
                // is meaningful.
                if (!m_Pending.config.discardMetrics)
                {
                    m_Pending.metrics    = metrics;
                    m_Pending.hasMetrics = metrics.valid;
                }
                m_Results.push_back(m_Pending);
                if (m_Pending.hasMetrics)
                    vrf::LogInfo("benchmark[{}/{}] {}: CPU {:.3f} ms, GPU {:.3f} ms"
                                 ", holes {} px | frame FLIP {:.4f} SSIM {:.4f} PSNR {:.2f}"
                                 " | hole FLIP {:.4f} SSIM {:.4f} PSNR {:.2f}",
                                 m_ConfigIndex + 1,
                                 m_Configs.size(),
                                 m_Pending.config.tag,
                                 m_Pending.cpuMs,
                                 m_Pending.gpuMs,
                                 m_Pending.metrics.holePixels,
                                 m_Pending.metrics.flip.frame,
                                 m_Pending.metrics.ssim.frame,
                                 m_Pending.metrics.psnr.frame,
                                 m_Pending.metrics.flip.hole,
                                 m_Pending.metrics.ssim.hole,
                                 m_Pending.metrics.psnr.hole);
                else
                    vrf::LogInfo("benchmark[{}/{}] {}: CPU {:.3f} ms, GPU {:.3f} ms ({})",
                                 m_ConfigIndex + 1,
                                 m_Configs.size(),
                                 m_Pending.config.tag,
                                 m_Pending.cpuMs,
                                 m_Pending.gpuMs,
                                 m_Pending.config.nativeStereo ? "direct stereo: both eyes rendered, "
                                                                 "nothing to score" :
                                                                 "direct store: metrics discarded");

                m_MetricPhase = false;
                m_MetricFrame = 0;
                m_PhaseFrame  = 0;
                // The next configuration starts with a rendered frame; the stored time-warp
                // source belongs to this one.
                m_Core.discardTimeWarpHistory();
                if (++m_ConfigIndex >= m_Configs.size())
                {
                    m_Done = true;
                    writeCsv();
                    reportSummary();
                    m_CsvWritten = true;
                }
            }
            return;
        }

        ++m_PhaseFrame;
        m_OrbitAngle = m_OrbitStart + kOrbitStepPerFrame * static_cast<float>(m_PhaseFrame);
        // The first update after a metric phase includes that phase's WaitIdle in its
        // deltaSeconds. AppContext::kMinBenchmarkWarmupFrames keeps that frame inside the
        // warmup.
        if (m_PhaseFrame <= m_WarmupFrames || context.deltaSeconds <= 0.0f)
            return;

        m_CpuSeconds += context.deltaSeconds;
        const double gpuMs = context.gpuProfiler.LastFrameMs();
        if (gpuMs > 0.0)
        {
            m_GpuMs += gpuMs;
            ++m_GpuSamples;
            // Per-pass GPU time, summed from the profiler zones (addProfiledPass opens one
            // per frame graph pass).
            for (const auto& zone : context.gpuProfiler.Results())
            {
                auto& acc = m_ZoneMs[zone.name];
                acc.milliseconds += zone.milliseconds;
                acc.depth = zone.depth;
                ++acc.frames;
            }
        }
        if (++m_MeasuredFrames < m_MeasureFrames)
            return;

        const double cpuMs    = 1000.0 * static_cast<double>(m_CpuSeconds) / m_MeasuredFrames;
        const double avgGpuMs = m_GpuSamples != 0 ? m_GpuMs / static_cast<double>(m_GpuSamples) : 0.0;
        // Held until the metric phase completes the result and advances the configuration.
        m_Pending = Result {m_Configs[m_ConfigIndex], cpuMs, avgGpuMs, m_GpuSamples};

        m_ZoneResults.emplace_back(m_Configs[m_ConfigIndex].tag, std::move(m_ZoneMs));
        m_ZoneMs.clear();
        m_MeasuredFrames = 0;
        m_CpuSeconds     = 0.0f;
        m_GpuMs          = 0.0;
        m_GpuSamples     = 0;
        // Every configuration runs the metric phase; Config::discardMetrics decides whether
        // the result is kept.
        m_MetricPhase = true;
        m_MetricFrame = 0;
    }

    void BenchmarkMode::start(const AppContext& context)
    {
        m_Extent = resolveExtent(context);
        if (m_Extent.width == 0 || m_Extent.height == 0)
            return; // no layout yet; try again next update
        m_Started    = true;
        m_CsvWritten = false;
        vrf::LogInfo("benchmark: start - {} configurations at {}x{}, {} warmup + {} measured",
                     m_Configs.size(),
                     m_Extent.width,
                     m_Extent.height,
                     m_WarmupFrames,
                     m_MeasureFrames);
        // Log the resolved component settings of every scored configuration.
        for (const Config& config : m_Configs)
        {
            if (config.discardMetrics || config.nativeStereo)
                continue;
            RenderSettings resolved = context.renderSettings;
            applyConfig(resolved, config);
            // A time-warp configuration warps only on its reprojected frames, which use the
            // trimmed settings.
            if (resolved.warp.timeWarp)
                applyTimeWarpReprojectionTrim(resolved);
            vrf::LogInfo("benchmark: ablation state [{}] - depth-filling {}, silhouette-depth-repair {}",
                         config.tag,
                         resolved.disocclusion.depthFilling ? "ON" : "OFF",
                         resolved.disocclusion.repairSilhouetteDepth ? "ON" : "OFF");
            // The stored time-warp source has no visibility buffer, so this combination is
            // rejected.
            if (resolved.warp.timeWarp && resolved.disocclusion.visibilityBufferWarping)
            {
                vrf::LogError("benchmark: --time-warp with visibility-buffer warping enabled "
                              "in [{}]; the stored source has no visibility buffer. Exiting.",
                              config.tag);
                std::_Exit(EXIT_FAILURE);
            }
        }
        if (context.renderSettings.warp.timeWarp)
            vrf::LogInfo("benchmark: time-warp on - warping configurations alternate one "
                         "rendered stereo frame with one reprojected frame ({} warping); a "
                         "reprojected frame runs the forward pass, backward pass, pull-push and "
                         "present, without depth filling or FXAA; the measured mean is the "
                         "cost per displayed frame",
                         warpMethodDesc(context.renderSettings.warp.method).id);
    }

    // Returns to the idle state and clears the accumulators, so an aborted run leaves no
    // partial frames behind.
    void BenchmarkMode::reset()
    {
        m_Started         = false;
        m_Done            = false;
        m_ConfigIndex     = 0;
        m_PhaseFrame      = 0;
        m_MetricPhase     = false;
        m_MetricFrame     = 0;
        m_MeasuredFrames  = 0;
        m_CpuSeconds      = 0.0f;
        m_GpuMs           = 0.0;
        m_GpuSamples      = 0;
        m_OrbitAngle      = m_OrbitStart;
        m_VsyncFailLogged = false;
        m_ZoneMs.clear();
        m_ZoneResults.clear();
        m_Results.clear();
        m_Core.discardTimeWarpHistory();
    }

    PVW_REGISTER_MODE("benchmark", BenchmarkMode);
} // namespace pvw
