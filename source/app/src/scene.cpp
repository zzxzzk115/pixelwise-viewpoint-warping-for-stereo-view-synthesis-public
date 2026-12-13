// Scene loading: merges the model parts into one mesh, uploads geometry and textures, and
// resolves each submesh material into a draw item.
#include "scene.hpp"
#include "asset_paths.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "fbx_loader.hpp"
#include <vrf/asset/asset_cache.hpp>
#include <vrf/asset/loaders/gltf_loader.hpp>
#include <vrf/core/log.hpp>
#include <vrf/gpu/render_device.hpp>

namespace pvw
{
    namespace
    {
        [[nodiscard]] vrf::Expected<vrf::GpuTexture>
        makeSolidTexture(vrf::RenderDevice& device, const char* name, const uint8_t rgba[4])
        {
            vrf::Texture texture;
            texture.name   = name;
            texture.width  = 1;
            texture.height = 1;
            texture.format = VriFormat_RGBA8_UNORM;
            texture.data.assign(rgba, rgba + 4);
            texture.subresources.push_back(
                {.mipLevel = 0, .arrayLayer = 0, .offset = 0, .size = 4, .width = 1, .height = 1});
            // Scene textures are created with ConcurrentQueues so that passes on any queue can
            // sample them.
            return vrf::UploadTexture(device, texture, VriTextureUsage_ConcurrentQueues);
        }

        [[nodiscard]] uint32_t packUnormRgb8(const glm::vec3 color)
        {
            const glm::vec3 c        = glm::clamp(color, glm::vec3 {0.0f}, glm::vec3 {1.0f});
            const auto      quantize = [](const float value) { return static_cast<uint32_t>(value * 255.0f + 0.5f); };
            return quantize(c.r) | (quantize(c.g) << 8u) | (quantize(c.b) << 16u);
        }

        void offsetTextureReferences(vrf::Material& material, const int offset)
        {
            const auto remap = [offset](vrf::TextureRef& ref) {
                if (ref.Valid())
                    ref.index += offset;
            };
            std::visit(
                [&](auto& core) {
                    using T = std::decay_t<decltype(core)>;
                    if constexpr (std::is_same_v<T, vrf::UnlitMaterial>)
                    {
                        remap(core.colorTexture);
                    }
                    else if constexpr (std::is_same_v<T, vrf::PbrMetallicRoughnessMaterial>)
                    {
                        remap(core.baseColorTexture);
                        remap(core.metallicRoughnessTexture);
                        remap(core.normalTexture);
                        remap(core.occlusionTexture);
                        remap(core.emissiveTexture);
                    }
                    else if constexpr (std::is_same_v<T, vrf::PbrSpecularGlossinessMaterial>)
                    {
                        remap(core.diffuseTexture);
                        remap(core.specularGlossinessTexture);
                        remap(core.normalTexture);
                    }
                    else if constexpr (std::is_same_v<T, vrf::PhongMaterial>)
                    {
                        remap(core.diffuseTexture);
                        remap(core.specularTexture);
                        remap(core.normalTexture);
                        remap(core.emissiveTexture);
                    }
                },
                material.core);
            for (auto& [_, extension] : material.extensions)
                for (auto& [__, parameter] : extension.params)
                    if (auto* ref = std::get_if<vrf::TextureRef>(&parameter))
                        remap(*ref);
        }

        void appendMesh(vrf::Mesh& destination, vrf::Mesh source)
        {
            const uint32_t vertexOffset   = destination.VertexCount();
            const uint32_t indexOffset    = destination.IndexCount();
            const int      materialOffset = static_cast<int>(destination.materials.size());
            const int      textureOffset  = static_cast<int>(destination.textures.size());
            const uint32_t sourceVertices = source.VertexCount();

            const auto appendAttribute =
                [vertexOffset, sourceVertices](auto& destinationValues, auto& sourceValues, const auto& defaultValue) {
                    if (destinationValues.empty() && !sourceValues.empty())
                        destinationValues.resize(vertexOffset, defaultValue);
                    if (!destinationValues.empty())
                    {
                        if (sourceValues.empty())
                            destinationValues.resize(destinationValues.size() + sourceVertices, defaultValue);
                        else
                            destinationValues.insert(destinationValues.end(),
                                                     std::make_move_iterator(sourceValues.begin()),
                                                     std::make_move_iterator(sourceValues.end()));
                    }
                };

            destination.positions.insert(destination.positions.end(),
                                         std::make_move_iterator(source.positions.begin()),
                                         std::make_move_iterator(source.positions.end()));
            appendAttribute(destination.normals, source.normals, vrf::Normal {0.0f, 0.0f, 0.0f});
            appendAttribute(destination.tangents, source.tangents, vrf::Tangent {0.0f, 0.0f, 0.0f, 1.0f});
            appendAttribute(destination.colors, source.colors, vrf::Color {1.0f, 1.0f, 1.0f, 1.0f});
            appendAttribute(destination.texCoords0, source.texCoords0, vrf::TexCoord {0.0f, 0.0f});
            appendAttribute(destination.texCoords1, source.texCoords1, vrf::TexCoord {0.0f, 0.0f});
            destination.attributes |= source.attributes;

            destination.indices.reserve(destination.indices.size() + source.indices.size());
            for (const uint32_t index : source.indices)
                destination.indices.push_back(vertexOffset + index);

            for (vrf::Material& material : source.materials)
            {
                offsetTextureReferences(material, textureOffset);
                destination.materials.push_back(std::move(material));
            }
            destination.textures.insert(destination.textures.end(),
                                        std::make_move_iterator(source.textures.begin()),
                                        std::make_move_iterator(source.textures.end()));

            for (vrf::SubMesh& subMesh : source.subMeshes)
            {
                subMesh.indexOffset += indexOffset;
                subMesh.vertexOffset = 0;
                // Loader indices are absolute within each source mesh, so the vertex range must
                // include the destination vertex base after concatenation.
                subMesh.vertexCount += vertexOffset;
                if (subMesh.materialIndex >= 0)
                    subMesh.materialIndex += materialOffset;
                destination.subMeshes.push_back(std::move(subMesh));
            }
        }

        void applyTransform(vrf::Mesh& mesh, const glm::mat4& transform)
        {
            const glm::mat3 linear       = glm::mat3 {transform};
            const glm::mat3 normalMatrix = glm::transpose(glm::inverse(linear));

            for (glm::vec3& position : mesh.positions)
                position = glm::vec3 {transform * glm::vec4 {position, 1.0f}};

            for (glm::vec3& normal : mesh.normals)
            {
                const glm::vec3 transformed = normalMatrix * normal;
                const float     length2     = glm::dot(transformed, transformed);
                normal = length2 > 1e-20f ? transformed * glm::inversesqrt(length2) : glm::vec3 {0.0f};
            }

            for (glm::vec4& tangent : mesh.tangents)
            {
                const glm::vec3 transformed = linear * glm::vec3 {tangent};
                const float     length2     = glm::dot(transformed, transformed);
                tangent                     = glm::vec4 {
                    length2 > 1e-20f ? transformed * glm::inversesqrt(length2) : glm::vec3 {0.0f},
                    tangent.w,
                };
            }
            mesh.ComputeBounds();
        }
    } // namespace

    vrf::Expected<Scene> Scene::load(vrf::RenderDevice& device, const std::string& gltfPath)
    {
        return load(device, std::vector<std::string> {gltfPath});
    }

    vrf::Expected<Scene> Scene::load(vrf::RenderDevice& device, const std::vector<std::string>& gltfPaths)
    {
        std::vector<ScenePart> parts;
        parts.reserve(gltfPaths.size());
        for (const std::string& path : gltfPaths)
            parts.push_back({.gltfPath = path});
        return load(device, parts);
    }

    vrf::Expected<Scene> Scene::load(vrf::RenderDevice& device, const std::vector<ScenePart>& parts)
    {
        auto source = read(parts);
        if (!source)
            return std::unexpected(source.error());
        SceneUpload upload {device, std::move(*source)};
        for (;;)
        {
            const auto done = upload.step(std::numeric_limits<double>::infinity());
            if (!done)
                return std::unexpected(done.error());
            if (*done)
                return upload.finish();
        }
    }

    vrf::Expected<SceneSource> Scene::read(const std::vector<ScenePart>& parts, std::atomic<uint32_t>* partsRead)
    {
        if (parts.empty())
            return vrf::MakeError("scene: no glTF paths supplied");

        SceneSource  source;
        vrf::Mesh&   mesh      = source.mesh;
        std::string& sceneName = source.name;
        for (const ScenePart& part : parts)
        {
            const std::string gltfPath = AssetPath(part.gltfPath);
            sceneName += sceneName.empty() ? gltfPath : (" + " + gltfPath);
            // LoadModelCached caches generated tangents and encoded textures. The part transform
            // is applied afterwards because it belongs to the scene profile, not to the file.
            vrf::Mesh  partMesh;
            const auto loaded = part.orcaFbx ?
                                    LoadFbx(gltfPath,
                                            partMesh,
                                            {.directXNormalMaps  = true,
                                             .materialConvention = FbxMaterialConvention::OrcaMetallicRoughness}) :
                                    vrf::LoadModelCached(gltfPath, partMesh);
            if (!loaded)
            {
                auto error    = loaded.error();
                error.message = gltfPath + ": " + error.message;
                return std::unexpected(std::move(error));
            }
            applyTransform(partMesh, part.transform);
            if (mesh.positions.empty())
                mesh = std::move(partMesh);
            else
                appendMesh(mesh, std::move(partMesh));
            if (partsRead)
                partsRead->fetch_add(1, std::memory_order_relaxed);
        }
        mesh.ComputeBounds();
        source.requireTextures =
            std::any_of(parts.begin(), parts.end(), [](const ScenePart& part) { return part.orcaFbx; });
        return source;
    }

    SceneUpload::SceneUpload(vrf::RenderDevice& device, SceneSource&& source) :
        m_Device {device}, m_Source {std::move(source)}
    {}

    vrf::Expected<bool> SceneUpload::step(const double budgetSeconds)
    {
        vrf::RenderDevice& device = m_Device;
        const vrf::Mesh&   mesh   = m_Source.mesh;
        Scene&             scene  = m_Scene;

        if (!m_GeometryUploaded)
        {
            scene.m_Device    = &device;
            scene.m_BoundsMin = mesh.boundsMin;
            scene.m_BoundsMax = mesh.boundsMax;

            auto gpuMesh = vrf::UploadMesh(device, mesh);
            if (!gpuMesh)
            {
                return std::unexpected(gpuMesh.error());
            }
            scene.m_GpuMesh = std::move(*gpuMesh);

            // Fallbacks for unbound texture slots.
            {
                constexpr uint8_t kWhite[4]      = {255, 255, 255, 255};
                constexpr uint8_t kFlatNormal[4] = {128, 128, 255, 255};
                auto              white          = makeSolidTexture(device, "white", kWhite);
                auto              flatNormal     = makeSolidTexture(device, "flatNormal", kFlatNormal);
                if (!white || !flatNormal)
                {
                    return vrf::MakeError("scene: fallback texture creation failed");
                }
                scene.m_WhiteTexture      = std::move(*white);
                scene.m_FlatNormalTexture = std::move(*flatNormal);
            }
            scene.m_Textures.resize(mesh.textures.size());
            m_GeometryUploaded = true;
            return mesh.textures.empty();
        }

        // Upload every referenced texture. Unless the scene requires its textures (ORCA FBX), a
        // failed upload falls back to the material factors. Texture bytes are tallied per format
        // for the log.
        const bool strictTextures = m_Source.requireTextures;
        const auto start          = std::chrono::steady_clock::now();
        while (m_NextTexture < mesh.textures.size())
        {
            const size_t i = m_NextTexture++;
            if (strictTextures && device.Core().GetFormatSupport &&
                (device.Core().GetFormatSupport(device.Handle(), mesh.textures[i].format) & VriFormatSupport_Texture) ==
                    0)
                return vrf::MakeError("scene: unsupported ORCA texture format: " + mesh.textures[i].name);
            if (auto uploaded = vrf::UploadTexture(device, mesh.textures[i], VriTextureUsage_ConcurrentQueues))
            {
                const auto& src   = mesh.textures[i];
                uint64_t    bytes = 0;
                for (const auto& sub : src.subresources)
                    bytes += sub.size;
                auto& entry = m_TextureBytes[src.format];
                entry.first += bytes;
                ++entry.second;
                scene.m_Textures[i] = std::move(*uploaded);
                // Debug name shown in the Resource panel.
                device.Core().SetDebugName(scene.m_Textures[i].texture.get(),
                                           src.name.empty() ? "scene texture" : src.name.c_str());
            }
            else
            {
                if (strictTextures)
                    return vrf::MakeError("scene: required ORCA texture " + mesh.textures[i].name + ": " +
                                          uploaded.error().message);
                vrf::LogWarning("scene: texture {} upload failed: {}", i, uploaded.error().message);
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= budgetSeconds)
                break;
        }
        return m_NextTexture >= mesh.textures.size();
    }

    Scene SceneUpload::finish()
    {
        vrf::RenderDevice& device = m_Device;
        const vrf::Mesh&   mesh   = m_Source.mesh;
        Scene&             scene  = m_Scene;

        const auto textureView = [&](const vrf::TextureRef ref) -> VriDescriptor* {
            if (!ref.Valid() || static_cast<size_t>(ref.index) >= scene.m_Textures.size())
            {
                return nullptr;
            }
            return scene.m_Textures[ref.index].view;
        };
        // One DrawItem per submesh, with its material resolved to texture views and flags.
        // flagsGeometry holds the material flags in the low 16 bits and the geometry ID in the
        // high 16 bits. Geometry IDs start at 1; 0 denotes sky.
        scene.m_DrawItems.reserve(mesh.subMeshes.size());
        uint32_t geometryId = 1;
        for (const auto& subMesh : mesh.subMeshes)
        {
            DrawItem item;
            item.indexOffset             = subMesh.indexOffset;
            item.indexCount              = subMesh.indexCount;
            item.vertexOffset            = static_cast<int32_t>(subMesh.vertexOffset);
            item.constants.flagsGeometry = geometryId++ << 16u;

            // Per-submesh bounds for frustum culling, taken over the vertex range the draw
            // sources, which is a superset of the indexed vertices. Part transforms are baked into
            // the positions, so the bounds are in world space.
            const size_t vertexBegin = subMesh.vertexOffset;
            const size_t vertexEnd   = std::min(vertexBegin + subMesh.vertexCount, mesh.positions.size());
            for (size_t v = vertexBegin; v < vertexEnd; ++v)
            {
                const auto& p = mesh.positions[v];
                item.bounds.Add(glm::vec3 {p.x, p.y, p.z});
            }

            if (subMesh.materialIndex >= 0 && static_cast<size_t>(subMesh.materialIndex) < mesh.materials.size())
            {
                const vrf::Material& material = mesh.materials[subMesh.materialIndex];
                glm::vec3            emissiveFactor {0.0f};
                item.alphaMasking = material.alphaMode != vrf::AlphaMode::Opaque;
                item.doubleSided  = material.doubleSided;
                // BLEND materials are rendered as cutouts with a fixed 0.5 threshold.
                item.constants.alphaCutoff = material.alphaMode == vrf::AlphaMode::Blend ? 0.5f : material.alphaCutoff;

                if (const auto* pbr = std::get_if<vrf::PbrMetallicRoughnessMaterial>(&material.core))
                {
                    item.constants.baseColor       = pbr->baseColorFactor;
                    item.constants.metallicFactor  = pbr->metallicFactor;
                    item.constants.roughnessFactor = pbr->roughnessFactor;
                    emissiveFactor                 = pbr->emissiveFactor;
                    if (const auto strength = material.EmissiveStrength())
                        emissiveFactor *= *strength;

                    item.diffuse           = textureView(pbr->baseColorTexture);
                    item.metallicRoughness = textureView(pbr->metallicRoughnessTexture);
                    item.normal            = textureView(pbr->normalTexture);
                    item.ao                = textureView(pbr->occlusionTexture);
                    item.emissive          = textureView(pbr->emissiveTexture);

                    if (item.normal != nullptr && mesh.textures[pbr->normalTexture.index].format == VriFormat_BC5_UNORM)
                        item.constants.flagsGeometry |= kNormalMapRG;
                }
                else if (const auto* unlit = std::get_if<vrf::UnlitMaterial>(&material.core))
                {
                    item.constants.baseColor = unlit->color;
                    item.diffuse             = textureView(unlit->colorTexture);
                    item.constants.flagsGeometry |= kUnlitMaterial;
                }

                // OpenPBR parameters from the glTF KHR material extensions. Absent extensions keep
                // the defaults, which reproduce plain metallic-roughness.
                if (const auto specular = material.Specular())
                {
                    item.constants.specularWeight      = specular->factor;
                    item.constants.specularColorPacked = packUnormRgb8(specular->colorFactor);
                    item.specular                      = textureView(specular->texture);
                    item.specularColor                 = textureView(specular->colorTexture);
                }
                if (const auto ior = material.Ior())
                    // The G-buffer stores the IOR in one UNORM8 channel over [1, 3].
                    item.constants.specularIor = glm::clamp(*ior, 1.0f, 3.0f);
                if (const auto coat = material.Clearcoat())
                {
                    item.constants.coatWeight    = coat->factor;
                    item.constants.coatRoughness = coat->roughnessFactor;
                    item.coat                    = textureView(coat->texture);
                    item.coatRoughness           = textureView(coat->roughnessTexture);
                }

                if (item.diffuse)
                    item.constants.flagsGeometry |= kUseAlbedoTexture;
                if (item.metallicRoughness)
                    item.constants.flagsGeometry |= kUseMetallicRoughnessTexture;
                if (item.normal)
                    item.constants.flagsGeometry |= kUseNormalTexture;
                if (item.ao)
                    item.constants.flagsGeometry |= kUseAOTexture;
                if (item.emissive)
                    item.constants.flagsGeometry |= kUseEmissiveTexture;
                if (item.specular)
                    item.constants.flagsGeometry |= kUseSpecularTexture;
                if (item.specularColor)
                    item.constants.flagsGeometry |= kUseSpecularColorTexture;
                if (item.coat)
                    item.constants.flagsGeometry |= kUseCoatTexture;
                if (item.coatRoughness)
                    item.constants.flagsGeometry |= kUseCoatRoughnessTexture;

                item.constants.emissiveFactorR = emissiveFactor.r;
                item.constants.emissiveFactorG = emissiveFactor.g;
                item.constants.emissiveFactorB = emissiveFactor.b;
            }

            // Every statically used binding needs a valid descriptor. The unset flags keep the
            // shader from sampling the fallbacks.
            const auto orFallback = [&](VriDescriptor*& view, VriDescriptor* fallback) {
                if (!view)
                {
                    view = fallback;
                }
            };
            orFallback(item.diffuse, scene.m_WhiteTexture.view);
            orFallback(item.metallic, scene.m_WhiteTexture.view);
            orFallback(item.roughness, scene.m_WhiteTexture.view);
            orFallback(item.normal, scene.m_FlatNormalTexture.view);
            orFallback(item.ao, scene.m_WhiteTexture.view);
            orFallback(item.emissive, scene.m_WhiteTexture.view);
            orFallback(item.metallicRoughness, scene.m_WhiteTexture.view);
            orFallback(item.specular, scene.m_WhiteTexture.view);
            orFallback(item.specularColor, scene.m_WhiteTexture.view);
            orFallback(item.coat, scene.m_WhiteTexture.view);
            orFallback(item.coatRoughness, scene.m_WhiteTexture.view);

            scene.m_DrawItems.push_back(item);
        }

        device.Core().SetDebugName(scene.m_GpuMesh.vertexBuffer.get(), "scene vertices");
        device.Core().SetDebugName(scene.m_GpuMesh.indexBuffer.get(), "scene indices");
        vrf::LogInfo("scene: {} - {} vertices, {} submeshes, {} textures",
                     m_Source.name,
                     scene.m_GpuMesh.vertexCount,
                     scene.m_DrawItems.size(),
                     scene.m_Textures.size());
        vrf::LogInfo("scene:   bounds min ({:.2f}, {:.2f}, {:.2f}) max ({:.2f}, {:.2f}, {:.2f})",
                     scene.m_BoundsMin.x,
                     scene.m_BoundsMin.y,
                     scene.m_BoundsMin.z,
                     scene.m_BoundsMax.x,
                     scene.m_BoundsMax.y,
                     scene.m_BoundsMax.z);
        {
            uint64_t total = 0;
            for (const auto& [format, entry] : m_TextureBytes)
            {
                total += entry.first;
                vrf::LogInfo("scene:   textures format {} - {} images, {:.1f} MB",
                             static_cast<int>(format),
                             entry.second,
                             static_cast<double>(entry.first) / (1024.0 * 1024.0));
            }
            const uint64_t vertexBytes = scene.m_GpuMesh.vertexCount * sizeof(float) * 3;
            vrf::LogInfo("scene:   texture total {:.1f} MB (geometry adds at least {:.1f} MB of "
                         "positions, plus the other attributes and indices)",
                         static_cast<double>(total) / (1024.0 * 1024.0),
                         static_cast<double>(vertexBytes) / (1024.0 * 1024.0));
        }
        return std::move(scene);
    }

    void Scene::setTransform(const glm::mat4& transform)
    {
        for (auto& item : m_DrawItems)
        {
            item.constants.modelMatrix = transform;
        }
    }
} // namespace pvw
