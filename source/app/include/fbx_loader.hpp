// FBX mesh import, adapted from the FBX loader of the VRI-Framework.
#pragma once

#include <string_view>

#include "vrf/asset/mesh.hpp"
#include "vrf/core/result.hpp"

namespace pvw
{
    enum class FbxMaterialConvention
    {
        Phong,
        // NVIDIA ORCA assets: diffuse = base color, specular RGB = occlusion, roughness,
        // metalness. Their Phong factors are placeholders and do not modulate the maps.
        OrcaMetallicRoughness
    };

    struct FbxImportOptions
    {
        bool loadTextures    = true;
        bool flipTexCoordY   = true;
        bool convertToMeters = true;
        // Source normal-map convention before any UV flip. Tangent handedness
        // accounts for both choices, avoiding a double inversion of green.
        bool                  directXNormalMaps  = false;
        FbxMaterialConvention materialConvention = FbxMaterialConvention::Phong;
    };

    // Static triangle/quadrilateral meshes. Bakes node/geometric transforms; keeps
    // the source axis convention (callers may apply their scene transform).
    // Missing referenced textures and unsupported polygons are reported as errors.
    // Available on every build; returns an error when pvw_loader_fbx is disabled.
    [[nodiscard]] vrf::Expected<void>
    LoadFbx(std::string_view path, vrf::Mesh& out, const FbxImportOptions& options = {});
} // namespace pvw
