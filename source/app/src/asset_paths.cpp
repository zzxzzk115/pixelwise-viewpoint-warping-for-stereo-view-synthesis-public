// Asset root and shader library paths: build-time defaults that the command line can override.
#include "asset_paths.hpp"

#include <filesystem>
#include <system_error>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__APPLE__)
#include <cstdint>
#include <mach-o/dyld.h>
#endif

#ifndef PVW_DEFAULT_ASSET_ROOT
#define PVW_DEFAULT_ASSET_ROOT "assets"
#endif
#ifndef PVW_DEFAULT_SHADER_LIBRARY
#define PVW_DEFAULT_SHADER_LIBRARY "assets/shaders/pvw.vshlib"
#endif

namespace pvw
{
    namespace
    {
        std::filesystem::path dataRoot {PVW_DEFAULT_ASSET_ROOT};
        std::string           shaderPath {PVW_DEFAULT_SHADER_LIBRARY};

        // Directory of the running executable, or an empty path if it cannot be determined.
        std::filesystem::path executableDirectory()
        {
            namespace fs = std::filesystem;
#if defined(_WIN32)
            wchar_t     buffer[32768];
            const DWORD length = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(std::size(buffer)));
            if (length == 0 || length >= std::size(buffer))
                return {};
            return fs::path {buffer}.parent_path();
#elif defined(__APPLE__)
            char     buffer[4096];
            uint32_t size = sizeof(buffer);
            if (_NSGetExecutablePath(buffer, &size) != 0)
                return {};
            std::error_code error;
            const fs::path  resolved = fs::canonical(buffer, error);
            return error ? fs::path {} : resolved.parent_path();
#else
            std::error_code error;
            const fs::path  resolved = fs::read_symlink("/proc/self/exe", error);
            return error ? fs::path {} : resolved.parent_path();
#endif
        }

        // A build-time default that is relative belongs to a bundled build, whose assets are
        // next to the executable; it is resolved against that directory. A path given on the
        // command line is resolved against the working directory.
        std::filesystem::path resolve(std::string_view given, const char* fallback)
        {
            namespace fs = std::filesystem;
            if (!given.empty())
                return fs::absolute(fs::path {given}).lexically_normal();
            const fs::path builtIn {fallback};
            const fs::path base = builtIn.is_relative() ? executableDirectory() : fs::path {};
            return fs::absolute(base.empty() ? builtIn : base / builtIn).lexically_normal();
        }
    } // namespace

    bool ConfigureAssetPaths(std::string_view assetRoot, std::string_view shaderLibrary, std::string& error)
    {
        namespace fs = std::filesystem;
        try
        {
            const auto root   = resolve(assetRoot, PVW_DEFAULT_ASSET_ROOT);
            const auto shader = resolve(shaderLibrary, PVW_DEFAULT_SHADER_LIBRARY);
            if (!fs::is_directory(root))
            {
                error = "asset root does not exist: " + root.string() + " (set --asset-root)";
                return false;
            }
            if (!fs::is_regular_file(shader))
            {
                error = "shader library does not exist: " + shader.string() + " (build pvw or set --shader-library)";
                return false;
            }
            dataRoot   = root;
            shaderPath = shader.generic_string();
            error.clear();
            return true;
        }
        catch (const fs::filesystem_error& e)
        {
            error = e.what();
            return false;
        }
    }

    // Relative paths under assets/models or assets/textures are redirected to the asset root.
    // Other paths are returned unchanged.
    std::string AssetPath(std::string_view path)
    {
        const std::filesystem::path input {path};
        if (!input.is_absolute())
        {
            const auto normalized = input.lexically_normal();
            auto       part       = normalized.begin();
            if (part != normalized.end() && *part++ == "assets" && part != normalized.end() &&
                (*part == "models" || *part == "textures"))
                return (dataRoot / normalized.lexically_relative("assets")).generic_string();
        }
        return std::string {path};
    }

    const std::string& ShaderLibraryPath() { return shaderPath; }
} // namespace pvw
