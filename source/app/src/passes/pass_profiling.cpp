// GPU profiler used by the per-pass timing zones of addProfiledPass.

#include "passes/pass_profiling.hpp"

namespace pvw
{
    namespace
    {
        // Set only while the frame graph executes; null otherwise.
        vrf::GpuProfiler* g_framePassProfiler = nullptr;
    } // namespace

    void setFramePassProfiler(vrf::GpuProfiler* profiler) { g_framePassProfiler = profiler; }

    vrf::GpuProfiler* framePassProfiler() { return g_framePassProfiler; }
} // namespace pvw
