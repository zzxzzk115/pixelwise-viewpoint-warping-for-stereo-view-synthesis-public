/*
 * Retrieval of the built-in scenes at run time. A scene directory that is missing from the asset
 * root is downloaded as zip archives from the release page of the repository, verified against
 * its SHA-256 checksum and extracted. A failed transfer is retried and continues where it
 * stopped. The call blocks, so it runs on the scene reader thread;
 * AssetFetchProgress carries its state to the thread that draws the user interface.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include <vrf/core/result.hpp>
#include <vrf/net/download.hpp>

namespace pvw
{
    struct AssetFetchOptions
    {
        bool        enabled {true};
        std::string baseUrl; // empty = the release page of the repository
    };

    struct AssetFetchProgress
    {
        enum class Phase : uint32_t
        {
            Idle,
            Downloading,
            Extracting
        };
        std::atomic<Phase>       phase {Phase::Idle};
        std::atomic<const char*> archive {nullptr}; // file name of the current archive
        std::atomic<uint32_t>    archiveIndex {0};  // 1-based
        std::atomic<uint32_t>    archiveCount {0};
        // Bytes and attempt of the current step. Setting transfer.cancel stops the fetch, which
        // then returns an error.
        vrf::net::TransferProgress transfer;
    };

    // Downloads every built-in scene that `modelPaths` (paths as written in the scene profiles,
    // e.g. assets/models/Intel_Sponza/scene.gltf) refers to and that is missing from the asset
    // root. Paths outside the built-in scenes and files that exist are left alone.
    [[nodiscard]] vrf::Expected<void> FetchMissingScenes(const std::vector<std::string>& modelPaths,
                                                         const AssetFetchOptions&        options,
                                                         AssetFetchProgress&             progress);
} // namespace pvw
