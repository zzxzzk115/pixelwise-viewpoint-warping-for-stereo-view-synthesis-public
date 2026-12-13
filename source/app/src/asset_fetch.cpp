// Run-time download of the built-in scenes. The transfer, the SHA-256 verification and the zip
// extraction are provided by vrf (vrf/net/download.hpp).
#include "asset_fetch.hpp"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <span>
#include <string_view>
#include <system_error>

#include <vrf/core/log.hpp>
#include <vrf/core/sha256.hpp>

#include "asset_paths.hpp"

namespace pvw
{
    namespace
    {
        namespace fs = std::filesystem;

        constexpr const char* kDefaultBaseUrl =
            "https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/releases/"
            "download/assets-v1";

        struct Archive
        {
            const char* name;
            const char* sha256;
            uint64_t    size; // bytes, for the progress display before the server reports it
        };

        // Archives of one scene directory under assets/models, in extraction order. The archive
        // with the scene file comes last, so the presence of that file implies a complete
        // directory.
        struct SceneArchives
        {
            const char*              directory;
            std::span<const Archive> archives;
        };

        constexpr Archive kSponza[] {
            {"Intel_Sponza_textures_1.zip",
             "1f434bb3403e3c59fd946668b5c88805c378eb5dad1d38a91a065d3ecc5213c4",
             1096525649ull},
            {"Intel_Sponza_textures_2.zip",
             "8b4f5eb998d01527ced3bdc524fc67b896671bebd4bdddac4272a5bfefb4b78b",
             1083901597ull},
            {"Intel_Sponza_scene.zip",
             "f1277a6e32d3a516042719afc76b0b028d36f9381af1c346276ed87e270a8a76",
             181913235ull},
        };
        constexpr Archive kSponzaTree[] {
            {"Intel_Sponza_Tree.zip", "926b7c9d1705437366b6e451e4fadbe4f556813a7f56d408c8ac75781b137d13", 157752809ull},
        };
        constexpr Archive kEhrengrab[] {
            {"Ehrengrab_Johannes_Benk.zip",
             "75a19e2e74f3024e159b28a0b780c22f86675a66432eef2293c60338c01f36d0",
             62381826ull},
        };
        // The exterior scene of Amazon Lumberyard Bistro v5.2 with the textures it uses, unmodified.
        constexpr Archive kBistro[] {
            {"BistroOfficial.zip", "9a9c4206659401872b5583fec93b6928a79d6cbd016f4e63310c23dff330607f", 604389350ull},
        };
        constexpr SceneArchives kScenes[] {
            {"Intel_Sponza", kSponza},
            {"Intel_Sponza_Tree", kSponzaTree},
            {"Ehrengrab_Johannes_Benk", kEhrengrab},
            {"BistroOfficial", kBistro},
        };

        const SceneArchives* findScene(const std::string_view directory)
        {
            for (const SceneArchives& scene : kScenes)
                if (directory == scene.directory)
                    return &scene;
            return nullptr;
        }
    } // namespace

    vrf::Expected<void> FetchMissingScenes(const std::vector<std::string>& modelPaths,
                                           const AssetFetchOptions&        options,
                                           AssetFetchProgress&             progress)
    {
        if (!options.enabled)
            return {};

        // Collect the missing built-in scenes and the models directory they belong in.
        std::vector<const SceneArchives*> missing;
        fs::path                          models;
        for (const std::string& path : modelPaths)
        {
            const fs::path written = fs::path {path}.lexically_normal();
            // Built-in scenes are written as assets/models/<directory>/<scene file>.
            auto part = written.begin();
            if (written.is_absolute() || std::distance(written.begin(), written.end()) != 4 || *part++ != "assets" ||
                *part++ != "models")
                continue;
            const SceneArchives* scene = findScene(part->string());
            const fs::path       file  = AssetPath(path);
            if (scene == nullptr || fs::exists(file))
                continue;
            if (std::find(missing.begin(), missing.end(), scene) == missing.end())
                missing.push_back(scene);
            models = file.parent_path().parent_path();
        }
        if (missing.empty())
            return {};

        uint32_t archiveCount = 0;
        for (const SceneArchives* scene : missing)
            archiveCount += static_cast<uint32_t>(scene->archives.size());
        progress.archiveCount.store(archiveCount, std::memory_order_relaxed);

        std::string baseUrl = options.baseUrl.empty() ? kDefaultBaseUrl : options.baseUrl;
        while (!baseUrl.empty() && baseUrl.back() == '/')
            baseUrl.pop_back();
        const fs::path staging = models / ".download";

        uint32_t index = 0;
        for (const SceneArchives* scene : missing)
        {
            for (const Archive& archive : scene->archives)
            {
                progress.archive.store(archive.name, std::memory_order_relaxed);
                progress.archiveIndex.store(++index, std::memory_order_relaxed);
                progress.phase.store(AssetFetchProgress::Phase::Downloading, std::memory_order_relaxed);

                // An archive kept from an interrupted run is used again if it is intact.
                const fs::path file   = staging / archive.name;
                const auto     digest = fs::exists(file) ? vrf::Sha256File(file) : vrf::Expected<std::string> {};
                if (!digest || *digest != archive.sha256)
                {
                    vrf::LogInfo("pvw: downloading {}", archive.name);
                    const vrf::net::DownloadOptions download {
                        .sha256 = archive.sha256, .expectedSize = archive.size, .userAgent = "pvw"};
                    if (auto downloaded =
                            vrf::net::DownloadFile(baseUrl + '/' + archive.name, file, download, &progress.transfer);
                        !downloaded)
                        return downloaded;
                }

                progress.phase.store(AssetFetchProgress::Phase::Extracting, std::memory_order_relaxed);
                vrf::LogInfo("pvw: extracting {}", archive.name);
                if (auto extracted = vrf::net::ExtractZip(file, models, &progress.transfer); !extracted)
                    return extracted;
                std::error_code removed;
                fs::remove(file, removed);
            }
        }
        std::error_code removed;
        fs::remove(staging, removed); // succeeds only if the directory is empty
        progress.phase.store(AssetFetchProgress::Phase::Idle, std::memory_order_relaxed);
        return {};
    }
} // namespace pvw
