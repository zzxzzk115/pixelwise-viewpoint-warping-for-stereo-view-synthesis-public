// GPU profiler zones around framegraph passes. The framegraph has no user-data slot, so the
// active profiler is a pointer the application sets for the duration of graph.execute(). Pass
// recording is assumed to be single-threaded.
#pragma once

#include <utility>

#include <fg/FrameGraph.hpp>

#include <vrf/fg/render_context.hpp>
#include <vrf/gpu/gpu_profiler.hpp>

namespace pvw
{
    // Set for the duration of graph.execute(); null otherwise, in which case zones do nothing.
    void              setFramePassProfiler(vrf::GpuProfiler*);
    vrf::GpuProfiler* framePassProfiler();

    class PassZone
    {
    public:
        PassZone(VriCommandBuffer* cmd, const char* name) : m_cmd {cmd}, m_profiler {framePassProfiler()}
        {
            if (m_profiler != nullptr && m_profiler->Enabled())
                m_profiler->BeginZone(m_cmd, name);
            else
                m_profiler = nullptr;
        }
        ~PassZone()
        {
            if (m_profiler != nullptr)
                m_profiler->EndZone(m_cmd);
        }
        PassZone(const PassZone&)            = delete;
        PassZone& operator=(const PassZone&) = delete;

    private:
        VriCommandBuffer* m_cmd {nullptr};
        vrf::GpuProfiler* m_profiler {nullptr};
    };

    // Same as fg.addCallbackPass<Data>(name, setup, execute), with a profiler zone around the
    // pass. The name is copied, because zone names are read after the frame has been recorded.
    template<typename Data, typename Setup, typename Execute>
    const Data& addProfiledPass(FrameGraph& fg, const char* name, Setup&& setup, Execute&& execute)
    {
        return fg.addCallbackPass<Data>(name,
                                        std::forward<Setup>(setup),
                                        [zoneName = std::string {name}, exec = std::forward<Execute>(execute)](
                                            const Data& data, FrameGraphPassResources& resources, void* ctx) {
                                            auto* rc = static_cast<vrf::fg::RenderContext*>(ctx);
                                            if (rc == nullptr)
                                            {
                                                exec(data, resources, ctx);
                                                return;
                                            }
                                            PassZone zone {rc->cmd, zoneName.c_str()};
                                            exec(data, resources, ctx);
                                        });
    }
} // namespace pvw
