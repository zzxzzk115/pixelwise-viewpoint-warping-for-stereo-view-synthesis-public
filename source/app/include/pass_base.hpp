/*
 * CRTP pipeline cache: a pass derives PassBase<Foo> and implements
 * createPipeline(const Desc&); getPipeline() caches by hashValue(desc).
 */
#pragma once

#include <cstddef>
#include <unordered_map>

#include <vrf/fg/render_context.hpp>
#include <vrf/gpu/render_device.hpp>

namespace pvw
{
    // Boost-style hash combine.
    template<class T>
    void hashCombine(std::size_t& seed, const T& v)
    {
        seed ^= std::hash<T> {}(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    template<class Derived>
    class PassBase
    {
    public:
        explicit PassBase(vrf::RenderDevice& device) : m_Device {device} {}
        ~PassBase()
        {
            for (auto& [_, pipeline] : m_Pipelines)
            {
                if (pipeline.pipeline)
                {
                    m_Device.Core().DestroyPipeline(pipeline.pipeline);
                }
                // Destroy the layout's GPU handle when this cache holds the last reference.
                if (pipeline.layout && pipeline.layout.use_count() == 1 && pipeline.layout->handle)
                {
                    m_Device.Core().DestroyPipelineLayout(pipeline.layout->handle);
                }
            }
        }

        PassBase(const PassBase&)            = delete;
        PassBase& operator=(const PassBase&) = delete;

    protected:
        // Desc is both the hash input and the argument of createPipeline, so every state term
        // that affects the pipeline is part of the key. A Desc holds only what the pipeline
        // bakes in, never push-constant data.
        template<class Desc>
            requires requires(const Desc& d) { hashValue(d); }
        [[nodiscard]] const vrf::fg::PassPipeline& getPipeline(const Desc& desc)
        {
            const std::size_t key = hashValue(desc);
            auto              it  = m_Pipelines.find(key);
            if (it == m_Pipelines.end())
                it = m_Pipelines.emplace(key, static_cast<Derived*>(this)->createPipeline(desc)).first;
            return it->second;
        }

        vrf::RenderDevice& m_Device;

    private:
        std::unordered_map<std::size_t, vrf::fg::PassPipeline> m_Pipelines;
    };
} // namespace pvw
