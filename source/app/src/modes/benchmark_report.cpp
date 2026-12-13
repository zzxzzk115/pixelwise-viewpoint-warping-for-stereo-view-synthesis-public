/*
 * Output of a benchmark run: the result CSV, the per-pass CSV, the Markdown report of the default
 * configurations, the report of the --benchmark-atomics sweep, the timing-consistency check and
 * the summary written to the log.
 */
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>

#include <vrf/core/log.hpp>

#include "benchmark_mode.hpp"

namespace pvw
{
    void BenchmarkMode::writeCsv() const
    {
        std::ofstream out {m_OutputPath, std::ios::trunc};
        if (!out)
        {
            vrf::LogError("benchmark: cannot write {}", m_OutputPath);
            return;
        }
        // width and height are the render resolution of the run. The metric columns come
        // last and are empty when not measured.
        out << "config,cpu_ms,gpu_ms,gpu_samples,width,height,warp_offset,warmup_frames,"
               "measure_frames,hole_px,rmse,psnr,ssim,flip,"
               "hole_rmse,hole_psnr,hole_ssim,hole_flip\n";
        for (const Result& result : m_Results)
        {
            out << result.config.tag << ',' << result.cpuMs << ',' << result.gpuMs << ',' << result.gpuSamples << ','
                << m_Extent.width << ',' << m_Extent.height << ',' << m_LastWarpOffset << ',' << m_WarmupFrames << ','
                << m_MeasureFrames << ',';
            if (result.hasMetrics)
            {
                const ImageMetrics& m = result.metrics;
                out << m.holePixels << ',' << m.rmse.frame << ',' << m.psnr.frame << ',' << m.ssim.frame << ','
                    << m.flip.frame << ',' << m.rmse.hole << ',' << m.psnr.hole << ',' << m.ssim.hole << ','
                    << m.flip.hole;
            }
            else
                out << ",,,,,,,,";
            out << '\n';
        }
        vrf::LogInfo("benchmark: wrote {} configurations to {}", m_Results.size(), m_OutputPath);
        writePassCsv();
        checkContention();
        if (m_AtomicsSweep)
            writeAtomicsReport();
        else
            writeSweepReport();
    }

    // Markdown report next to the CSV: the run conditions, one line per configuration and
    // the result of the timing-consistency check.
    void BenchmarkMode::writeSweepReport() const
    {
        const auto    dot  = m_OutputPath.find_last_of('.');
        const auto    path = (dot == std::string::npos ? m_OutputPath : m_OutputPath.substr(0, dot)) + "_report.md";
        std::ofstream out {path, std::ios::trunc};
        if (!out)
        {
            vrf::LogError("benchmark: cannot write {}", path);
            return;
        }
        out << "# Benchmark report\n\n"
            << m_Extent.width << "x" << m_Extent.height << ", " << m_WarmupFrames << " warmup + " << m_MeasureFrames
            << " measured frames per configuration, warp offset " << m_LastWarpOffset
            << " m. Full columns in the CSV beside this file; per-pass timings in _passes.csv.\n\n"
            << "| config | CPU ms | GPU ms | frame FLIP | hole FLIP | hole px |\n"
            << "| --- | --- | --- | --- | --- | --- |\n";
        char row[256];
        for (const Result& result : m_Results)
        {
            if (result.hasMetrics)
                std::snprintf(row,
                              sizeof(row),
                              "| %s | %.3f | %.3f | %.4f | %.4f | %llu |\n",
                              result.config.tag,
                              result.cpuMs,
                              result.gpuMs,
                              result.metrics.flip.frame,
                              result.metrics.flip.hole,
                              static_cast<unsigned long long>(result.metrics.holePixels));
            else
                std::snprintf(row,
                              sizeof(row),
                              "| %s | %.3f | %.3f | - | - | - |\n",
                              result.config.tag,
                              result.cpuMs,
                              result.gpuMs);
            out << row;
        }
        // The GBufferPass spread that checkContention() tests, recorded in the report.
        double lo = 0.0, hi = 0.0;
        for (const auto& [tag, zones] : m_ZoneResults)
        {
            const auto it = zones.find("GBufferPass");
            if (it == zones.end() || it->second.frames == 0)
                continue;
            const double ms = it->second.milliseconds / static_cast<double>(it->second.frames);
            if (lo == 0.0 || ms < lo)
                lo = ms;
            hi = std::max(hi, ms);
        }
        if (lo > 0.0)
        {
            std::snprintf(row,
                          sizeof(row),
                          "\nGBufferPass (same work in every configuration) spread: %.2fx - %s\n",
                          hi / lo,
                          hi / lo < 1.15 ? "configurations are comparable" :
                                           "warm-up too short or the GPU was shared; do not "
                                           "compare these configurations");
            out << row;
        }
        vrf::LogInfo("benchmark: wrote report to {}", path);
    }

    // Report of the --benchmark-atomics sweep (supplementary Sec. 5): forward-pass GPU time
    // per write variant and the share of the pass and of the frame attributed to the atomic
    // operation.
    void BenchmarkMode::writeAtomicsReport() const
    {
        struct Agg
        {
            double   sum {0.0};
            double   lo {0.0};
            double   hi {0.0};
            uint32_t n {0};
        };
        Agg  agg[kAtomicVariantCount];
        auto variantOf = [](const std::string& tag) -> int {
            if (tag.rfind("atomic-min", 0) == 0)
                return 0;
            if (tag.rfind("atomic-store", 0) == 0)
                return 1;
            return -1;
        };
        for (const auto& [tag, zones] : m_ZoneResults)
        {
            const int v = variantOf(tag);
            if (v < 0)
                continue;
            const auto it = zones.find("ComputeWarpForwardPass");
            if (it == zones.end() || it->second.frames == 0)
                continue;
            const double ms = it->second.milliseconds / static_cast<double>(it->second.frames);
            Agg&         a  = agg[v];
            a.lo            = a.n == 0 ? ms : std::min(a.lo, ms);
            a.hi            = a.n == 0 ? ms : std::max(a.hi, ms);
            a.sum += ms;
            ++a.n;
        }
        if (agg[0].n == 0 || agg[1].n == 0)
        {
            vrf::LogError("benchmark: atomics report needs both variants measured");
            return;
        }
        const double meanMin   = agg[0].sum / agg[0].n;
        const double meanStore = agg[1].sum / agg[1].n;
        const double atomicMs  = meanMin - meanStore;

        // Mean whole-frame GPU time of the atomic-minimum configurations.
        double   frameSum = 0.0;
        uint32_t frameN   = 0;
        for (const Result& result : m_Results)
            if (variantOf(result.config.tag) == 0 && result.gpuMs > 0.0)
            {
                frameSum += result.gpuMs;
                ++frameN;
            }
        const double frameMs = frameN != 0 ? frameSum / frameN : 0.0;

        const auto    dot  = m_OutputPath.find_last_of('.');
        const auto    path = (dot == std::string::npos ? m_OutputPath : m_OutputPath.substr(0, dot)) + "_atomics.md";
        std::ofstream out {path, std::ios::trunc};
        if (!out)
        {
            vrf::LogError("benchmark: cannot write {}", path);
            return;
        }
        const auto spreadPct = [](const Agg& a) {
            const double mean = a.sum / a.n;
            return mean > 0.0 ? 100.0 * (a.hi - a.lo) / mean : 0.0;
        };
        char buf[1536];
        std::snprintf(buf,
                      sizeof(buf),
                      "# Atomic write variants of the forward pass\n\n"
                      "%ux%u, %u warmup + %u measured frames per configuration, %zu repetitions "
                      "interleaved in one process. The timings are comparable only if the run log "
                      "shows no timing-consistency warning.\n\n"
                      "| forward-pass variant | ComputeWarpForwardPass (ms) | spread | delta |\n"
                      "| --- | --- | --- | --- |\n"
                      "| global atomic minimum | %.3f | %.1f %% | -- |\n"
                      "| direct store, same addresses | %.3f | %.1f %% | -%.3f = the atomic operation |\n\n"
                      "The atomic operation is %.1f %% of the pass; with the whole GPU frame at "
                      "%.3f ms that is %.2f %% of the frame.\n",
                      m_Extent.width,
                      m_Extent.height,
                      m_WarmupFrames,
                      m_MeasureFrames,
                      kAtomicReps,
                      meanMin,
                      spreadPct(agg[0]),
                      meanStore,
                      spreadPct(agg[1]),
                      atomicMs,
                      meanMin > 0.0 ? 100.0 * atomicMs / meanMin : 0.0,
                      frameMs,
                      frameMs > 0.0 ? 100.0 * atomicMs / frameMs : 0.0);
        out << buf;

        // Output quality of the atomic-minimum configurations, per repetition, as a check
        // that the timed pass produced a valid warp. Whole-frame scores are listed because
        // an incorrect forward pass corrupts the warped region outside the hole mask.
        out << "\n## Output quality (atomic-minimum configurations)\n\n"
            << "| rep | hole px | frame FLIP | frame SSIM | frame PSNR (dB) | hole FLIP |\n"
            << "| --- | --- | --- | --- | --- | --- |\n";
        uint32_t scored = 0;
        for (const Result& result : m_Results)
        {
            if (variantOf(result.config.tag) != 0 || !result.hasMetrics)
                continue;
            const ImageMetrics& m = result.metrics;
            std::snprintf(buf,
                          sizeof(buf),
                          "| `%s` | %llu | %.4f | %.4f | %.2f | %.4f |\n",
                          result.config.tag,
                          static_cast<unsigned long long>(m.holePixels),
                          m.flip.frame,
                          m.ssim.frame,
                          m.psnr.frame,
                          m.flip.hole);
            out << buf;
            ++scored;
        }
        if (scored == 0)
            out << "| **none** | -- | -- | -- | -- | -- |\n\n"
                   "> No atomic-minimum configuration was scored in this run, so the output "
                   "of the timed pass is unverified.\n";
        out << "\nThe direct-store configurations run the same metric phase, so that every "
               "configuration is preceded by the same untimed work, but their scores are "
               "discarded: a direct store does not resolve visibility and its output is not "
               "a valid warp. Their timings are a diagnostic reference for the cost of the "
               "atomic operation.\n";

        vrf::LogInfo("benchmark: wrote atomics report to {}", path);
    }

    // Timing-consistency check. GBufferPass and ShadowPass do the same work in every
    // configuration, so the ratio of their slowest to their fastest mean across
    // configurations shows whether the timings were disturbed, for example by another
    // process using the GPU or by a warmup that is too short. A ratio of 1.15 or more is
    // reported.
    void BenchmarkMode::checkContention() const
    {
        constexpr const char* kInvariantPasses[] = {"GBufferPass", "ShadowPass"};
        for (const char* pass : kInvariantPasses)
        {
            double lo = 0.0, hi = 0.0;
            for (const auto& [tag, zones] : m_ZoneResults)
            {
                const auto it = zones.find(pass);
                if (it == zones.end() || it->second.frames == 0)
                    continue;
                const double ms = it->second.milliseconds / static_cast<double>(it->second.frames);
                if (lo == 0.0 || ms < lo)
                    lo = ms;
                hi = std::max(hi, ms);
            }
            if (lo <= 0.0)
                continue;
            const double spread = hi / lo;
            if (spread < 1.15)
                continue;
            vrf::LogWarning("benchmark: {} does the same work in every configuration but took "
                            "{:.3f} to {:.3f} ms ({:.1f}x). Either the warm-up was too short "
                            "(--benchmark-warmup) or another program was using the GPU; the "
                            "timings of this run should not be compared across configurations.",
                            pass,
                            lo,
                            hi,
                            spread);
        }
    }

    // Per-pass GPU time in long format, one line per (configuration, pass). The whole-frame
    // GPU time is dominated by the reference eye's raster passes, which are the same in
    // every configuration.
    void BenchmarkMode::writePassCsv() const
    {
        if (m_ZoneResults.empty())
            return;
        const auto    dot  = m_OutputPath.find_last_of('.');
        const auto    path = (dot == std::string::npos ? m_OutputPath : m_OutputPath.substr(0, dot)) + "_passes.csv";
        std::ofstream out {path, std::ios::trunc};
        if (!out)
        {
            vrf::LogError("benchmark: cannot write {}", path);
            return;
        }
        out << "config,pass,depth,ms,frames\n";
        for (const auto& [tag, zones] : m_ZoneResults)
            for (const auto& [name, acc] : zones)
            {
                if (acc.frames == 0)
                    continue;
                out << tag << ',' << name << ',' << acc.depth << ','
                    << acc.milliseconds / static_cast<double>(acc.frames) << ',' << acc.frames << '\n';
            }
        vrf::LogInfo("benchmark: wrote per-pass timings to {}", path);
    }

    void BenchmarkMode::reportSummary() const
    {
        for (const Result& result : m_Results)
            vrf::LogInfo("  {:<26} CPU {:.3f} ms | GPU {:.3f} ms", result.config.tag, result.cpuMs, result.gpuMs);
    }
} // namespace pvw
