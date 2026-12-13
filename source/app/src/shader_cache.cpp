// Shader lookup across the loaded cooked shader libraries.
#include "shader_cache.hpp"

#include <vrf/core/log.hpp>

namespace pvw
{
    void ShaderCache::loadDomains(const std::vector<std::string>& libraryPaths)
    {
        for (const auto& path : libraryPaths)
        {
            auto loaded = vrf::ShaderLibrary::LoadFromFile(path);
            if (loaded)
            {
                m_Libraries.push_back(std::move(*loaded));
                vrf::LogInfo("pvw: shader library loaded: {}", path);
            }
        }
    }

    vrf::Expected<vrf::ResolvedShader> ShaderCache::resolve(const std::string_view                 shaderId,
                                                            const vrf::ShaderStage                 stage,
                                                            const std::vector<vrf::ShaderKeyword>& keywords) const
    {
        for (const auto& library : m_Libraries)
        {
            if (auto resolved = library.Resolve(shaderId, stage, keywords))
            {
                return resolved;
            }
        }
        return vrf::MakeError(VriResult_Failure,
                              "ShaderCache: shader not found in any loaded domain: " + std::string(shaderId));
    }
} // namespace pvw
