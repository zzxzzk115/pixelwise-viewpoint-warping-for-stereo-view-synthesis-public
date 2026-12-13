#pragma once

#include <string>
#include <string_view>

namespace pvw
{
    // Configure once before constructing the app; never changes the process working directory.
    [[nodiscard]] bool
    ConfigureAssetPaths(std::string_view assetRoot, std::string_view shaderLibrary, std::string& error);
    [[nodiscard]] std::string        AssetPath(std::string_view path);
    [[nodiscard]] const std::string& ShaderLibraryPath();
} // namespace pvw
