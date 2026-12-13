/*
 * Access to the cooked shader library (assets/shaders/pvw.vshlib). Shader variants are selected
 * by keywords baked into the library.
 */
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <vrf/gpu/shader_library.hpp>

namespace pvw
{
    class ShaderCache
    {
    public:
        // Loads every library that exists; missing files are skipped.
        void loadDomains(const std::vector<std::string>& libraryPaths);

        // Resolves across the loaded libraries; the first match is returned.
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader>
        resolve(std::string_view                       shaderId,
                vrf::ShaderStage                       stage,
                const std::vector<vrf::ShaderKeyword>& keywords = {}) const;

        // Whether a shader stage exists, for disabling GUI options. A stage that depends on a
        // keyword must be queried with that keyword.
        [[nodiscard]] bool has(std::string_view                       shaderId,
                               vrf::ShaderStage                       stage,
                               const std::vector<vrf::ShaderKeyword>& keywords = {}) const
        {
            return resolve(shaderId, stage, keywords).has_value();
        }

        [[nodiscard]] bool empty() const { return m_Libraries.empty(); }

    private:
        std::vector<vrf::ShaderLibrary> m_Libraries;
    };
} // namespace pvw
