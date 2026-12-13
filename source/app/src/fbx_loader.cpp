// FBX mesh import through OpenFBX, adapted from the FBX loader of VRI-Framework.
#include "fbx_loader.hpp"

#ifdef PVW_ENABLE_FBX
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <unordered_map>

#include <glm/gtc/type_ptr.hpp>
#include <ofbx.h>

#include "vrf/asset/loaders/ktx_loader.hpp"

namespace pvw
{
    using namespace vrf;
    namespace
    {
        std::string Text(ofbx::DataView value)
        {
            return value.begin ? std::string(reinterpret_cast<const char*>(value.begin),
                                             reinterpret_cast<const char*>(value.end)) :
                                 std::string {};
        }

        struct VertexKey
        {
            int  position, normal, uv;
            bool operator==(const VertexKey&) const = default;
        };
        struct VertexHash
        {
            size_t operator()(const VertexKey& key) const
            {
                size_t result = static_cast<size_t>(key.position);
                result        = result * 16777619u ^ static_cast<size_t>(key.normal);
                return result * 16777619u ^ static_cast<size_t>(key.uv);
            }
        };

        glm::dmat4 Matrix(const ofbx::DMatrix& value) { return glm::make_mat4(value.m); }

        const ofbx::IElementProperty* Property(const ofbx::Material& material, std::string_view name)
        {
            for (auto* group = material.element.getFirstChild(); group; group = group->getSibling())
            {
                if (Text(group->getID()) != "Properties70")
                    continue;
                for (auto* entry = group->getFirstChild(); entry; entry = entry->getSibling())
                {
                    auto* value = entry->getFirstProperty();
                    if (Text(entry->getID()) != "P" || !value || Text(value->getValue()) != name)
                        continue;
                    for (int i = 0; i < 4 && value; ++i)
                        value = value->getNext();
                    return value;
                }
            }
            return nullptr;
        }

        float Number(const ofbx::Material& material, std::string_view name, float fallback)
        {
            const auto* value = Property(material, name);
            return value ? static_cast<float>(value->getValue().toDouble()) : fallback;
        }

        Vec3 Color(const ofbx::Material& material, std::string_view name, Vec3 fallback)
        {
            const auto* value  = Property(material, name);
            Vec3        result = fallback;
            for (int component = 0; component < 3; ++component)
            {
                if (!value)
                    return fallback;
                result[component] = static_cast<float>(value->getValue().toDouble());
                value             = value->getNext();
            }
            return result;
        }

        float Opacity(const ofbx::Material& material)
        {
            return std::clamp(1.0f - Number(material, "TransparencyFactor", 0.0f), 0.0f, 1.0f);
        }
    } // namespace

    Expected<void> LoadFbx(std::string_view path, Mesh& out, const FbxImportOptions& options)
    {
        namespace fs = std::filesystem;
        std::ifstream file(fs::path(path), std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0)
            return MakeError("LoadFbx: cannot read " + std::string(path));
        std::vector<ofbx::u8> bytes(static_cast<size_t>(file.tellg()));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
            return MakeError("LoadFbx: incomplete file " + std::string(path));
        const auto flags =
            ofbx::LoadFlags::IGNORE_ANIMATIONS | ofbx::LoadFlags::IGNORE_CAMERAS | ofbx::LoadFlags::IGNORE_LIGHTS;
        const auto                                       destroy = [](ofbx::IScene* scene) { scene->destroy(); };
        std::unique_ptr<ofbx::IScene, decltype(destroy)> scene(
            ofbx::load(bytes.data(), bytes.size(), static_cast<ofbx::u16>(flags)), destroy);
        if (!scene)
            return MakeError("LoadFbx: " + std::string(ofbx::getError()));

        Mesh mesh;
        mesh.name       = std::string(path);
        mesh.attributes = VertexAttribute::Position | VertexAttribute::Normal | VertexAttribute::TexCoord0;
        std::unordered_map<const ofbx::Material*, int> materials;
        std::unordered_map<std::string, int>           textures;
        const auto                                     base = fs::path(path).parent_path();
        const auto loadTexture = [&](const ofbx::Texture* texture) -> Expected<TextureRef> {
            if (!texture || !options.loadTextures)
                return TextureRef {};
            auto name = Text(texture->getRelativeFileName());
            if (name.empty())
                name = Text(texture->getFileName());
            std::replace(name.begin(), name.end(), '\\', '/');
            fs::path        resolved = base / name;
            std::error_code error;
            const auto      regularFile = [&](const fs::path& candidate) {
                const bool regular = fs::is_regular_file(candidate, error);
                // A missing path is not an error here; the caller retries with the file name alone.
                if (error == std::errc::no_such_file_or_directory || error == std::errc::not_a_directory)
                    error.clear();
                return regular;
            };
            bool regular = regularFile(resolved);
            if (error)
                return MakeError("LoadFbx: texture path " + name + ": " + error.message());
            if (!regular)
            {
                resolved = base / fs::path(name).filename();
                regular  = regularFile(resolved);
                if (error)
                    return MakeError("LoadFbx: texture path " + name + ": " + error.message());
            }
            if (!regular)
                return MakeError("LoadFbx: missing texture " + name);
            const auto canonical = fs::weakly_canonical(resolved, error);
            if (error)
                return MakeError("LoadFbx: texture path " + name + ": " + error.message());
            const auto key = canonical.generic_string();
            if (const auto found = textures.find(key); found != textures.end())
                return TextureRef {found->second};
            Texture loaded;
            if (auto result = LoadTexture(key, loaded); !result)
                return std::unexpected(result.error());
            const int index = static_cast<int>(mesh.textures.size());
            mesh.textures.push_back(std::move(loaded));
            textures.emplace(key, index);
            return TextureRef {index};
        };
        const auto loadMaterial = [&](const ofbx::Material* source) -> Expected<int> {
            if (!source)
                return -1;
            if (const auto found = materials.find(source); found != materials.end())
                return found->second;
            Material material;
            material.name = source->name;
            std::array<TextureRef, ofbx::Texture::COUNT> refs;
            for (int slot = 0; slot < ofbx::Texture::COUNT; ++slot)
            {
                auto texture = loadTexture(source->getTexture(static_cast<ofbx::Texture::TextureType>(slot)));
                if (!texture)
                    return std::unexpected(texture.error());
                refs[slot] = *texture;
            }
            // OpenFBX v0.9 may leave absent material properties uninitialized, so each one is
            // read with an explicit default.
            const auto diffuse        = Color(*source, "DiffuseColor", Vec3(1.0f));
            const auto emissive       = Color(*source, "EmissiveColor", Vec3(0.0f));
            const auto emissionFactor = Number(*source, "EmissiveFactor", 0.0f);
            if (options.materialConvention == FbxMaterialConvention::OrcaMetallicRoughness)
            {
                PbrMetallicRoughnessMaterial pbr;
                pbr.baseColorFactor          = {diffuse.r, diffuse.g, diffuse.b, 1.0f};
                pbr.baseColorTexture         = refs[ofbx::Texture::DIFFUSE];
                pbr.normalTexture            = refs[ofbx::Texture::NORMAL];
                pbr.metallicRoughnessTexture = refs[ofbx::Texture::SPECULAR];
                // The R channel of the ORCA specular texture is reserved and zero throughout
                // Bistro v5.2, so it is not bound as glTF ambient occlusion.
                pbr.metallicFactor  = pbr.metallicRoughnessTexture.Valid() ? 1.0f : 0.0f;
                pbr.emissiveTexture = refs[ofbx::Texture::EMISSIVE];
                pbr.emissiveFactor  = Vec3(0.0f);
                if (pbr.emissiveTexture.Valid())
                    pbr.emissiveFactor = Vec3(1.0f);
                else if (emissionFactor != 0.0)
                    pbr.emissiveFactor = Vec3(emissive.r, emissive.g, emissive.b) * static_cast<float>(emissionFactor);
                material.core = pbr;
                // ORCA stores opacity in base-color alpha, including leaf cutouts.
                material.alphaMode   = pbr.baseColorTexture.Valid() ? AlphaMode::Mask : AlphaMode::Opaque;
                material.doubleSided = material.name.ends_with(".DoubleSided");
            }
            else
            {
                PhongMaterial phong;
                phong.opacity       = Opacity(*source);
                const auto specular = Color(*source, "SpecularColor", Vec3(0.2f));
                phong.diffuse =
                    Vec4(Vec3(diffuse.r, diffuse.g, diffuse.b) * Number(*source, "DiffuseFactor", 1.0f), phong.opacity);
                phong.specular  = Vec3(specular.r, specular.g, specular.b) * Number(*source, "SpecularFactor", 1.0f);
                phong.shininess = Number(*source, "Shininess", 20.0f);
                phong.emissive  = Vec3(emissive.r, emissive.g, emissive.b) * static_cast<float>(emissionFactor);
                phong.diffuseTexture  = refs[ofbx::Texture::DIFFUSE];
                phong.specularTexture = refs[ofbx::Texture::SPECULAR];
                phong.normalTexture   = refs[ofbx::Texture::NORMAL];
                phong.emissiveTexture = refs[ofbx::Texture::EMISSIVE];
                material.core         = phong;
                if (phong.opacity < 1.0f)
                    material.alphaMode = AlphaMode::Blend;
            }
            const int index = static_cast<int>(mesh.materials.size());
            mesh.materials.push_back(std::move(material));
            materials.emplace(source, index);
            return index;
        };

        const double scale = options.convertToMeters ? scene->getGlobalSettings()->UnitScaleFactor * 0.01 : 1.0;
        if (!std::isfinite(scale) || scale <= 0)
            return MakeError("LoadFbx: invalid unit scale");
        for (int m = 0; m < scene->getMeshCount(); ++m)
        {
            const auto* source    = scene->getMesh(m);
            const auto& data      = source->getGeometryData();
            const auto  positions = data.getPositions();
            const auto  normals   = data.getNormals();
            const auto  uvs       = data.getUVs();
            if (!positions.count)
                continue;
            if (normals.count != positions.count || uvs.count != positions.count)
                return MakeError("LoadFbx: static import requires per-corner normals and UVs: " +
                                 std::string(source->name));
            const glm::dmat4 transform   = Matrix(source->getGlobalTransform()) * Matrix(source->getGeometricMatrix());
            const double     determinant = glm::determinant(glm::dmat3(transform));
            // Only an exactly singular transform is rejected, so small scales stay valid. The
            // transformed attributes are validated below.
            if (!std::isfinite(determinant) || determinant == 0.0)
                return MakeError("LoadFbx: singular mesh transform");
            const auto normalTransform = glm::transpose(glm::inverse(glm::dmat3(transform)));
            std::unordered_map<VertexKey, uint32_t, VertexHash> vertices;
            for (int partitionIndex = 0; partitionIndex < data.getPartitionCount(); ++partitionIndex)
            {
                const auto partition = data.getPartition(partitionIndex);
                if (!partition.polygon_count)
                    continue;
                SubMesh sub;
                sub.name        = source->name;
                sub.indexOffset = static_cast<uint32_t>(mesh.indices.size());
                auto material   = loadMaterial(
                    partitionIndex < source->getMaterialCount() ? source->getMaterial(partitionIndex) : nullptr);
                if (!material)
                    return std::unexpected(material.error());
                sub.materialIndex = *material;
                for (int polygonIndex = 0; polygonIndex < partition.polygon_count; ++polygonIndex)
                {
                    const auto& polygon = partition.polygons[polygonIndex];
                    if (polygon.vertex_count < 3 || polygon.vertex_count > 4)
                        return MakeError("LoadFbx: only triangles and convex quads are supported");
                    int            corners[6];
                    const uint32_t count = ofbx::triangulate(data, polygon, corners);
                    if (determinant < 0)
                        for (uint32_t t = 0; t < count; t += 3)
                            std::swap(corners[t + 1], corners[t + 2]);
                    for (uint32_t c = 0; c < count; ++c)
                    {
                        const int corner = corners[c];
                        if (corner < 0 || corner >= positions.count)
                            return MakeError("LoadFbx: invalid polygon corner");
                        VertexKey key {positions.indices ? positions.indices[corner] : corner,
                                       normals.indices ? normals.indices[corner] : corner,
                                       uvs.indices ? uvs.indices[corner] : corner};
                        auto [found, inserted] =
                            vertices.try_emplace(key, static_cast<uint32_t>(mesh.positions.size()));
                        if (inserted)
                        {
                            const auto p      = positions.get(corner);
                            const auto n      = normals.get(corner);
                            const auto uv     = uvs.get(corner);
                            const auto world  = transform * glm::dvec4(p.x, p.y, p.z, 1.0);
                            const auto normal = normalTransform * glm::dvec3(n.x, n.y, n.z);
                            // Inverse-transpose scaling can make valid normals extremely small or large.
                            const double normalLength = std::hypot(normal.x, normal.y, normal.z);
                            if (!std::isfinite(world.x + world.y + world.z) || !std::isfinite(normal.x) ||
                                !std::isfinite(normal.y) || !std::isfinite(normal.z) || !std::isfinite(normalLength) ||
                                normalLength == 0.0)
                                return MakeError("LoadFbx: invalid position or normal");
                            const glm::vec2 texCoord(uv.x, options.flipTexCoordY ? 1.0f - uv.y : uv.y);
                            if (!std::isfinite(texCoord.x) || !std::isfinite(texCoord.y))
                                return MakeError("LoadFbx: invalid texture coordinate");
                            // Validate the final coordinates before narrowing to Mesh's float storage.
                            const auto position    = glm::dvec3(world) * scale;
                            const auto maxPosition = static_cast<double>((std::numeric_limits<float>::max)());
                            if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
                                !std::isfinite(position.z) || std::abs(position.x) > maxPosition ||
                                std::abs(position.y) > maxPosition || std::abs(position.z) > maxPosition)
                                return MakeError("LoadFbx: invalid position after unit scaling");
                            mesh.positions.emplace_back(position);
                            mesh.normals.emplace_back(normal / normalLength);
                            mesh.texCoords0.push_back(texCoord);
                        }
                        mesh.indices.push_back(found->second);
                    }
                }
                sub.indexCount  = static_cast<uint32_t>(mesh.indices.size()) - sub.indexOffset;
                sub.vertexCount = mesh.VertexCount();
                mesh.subMeshes.push_back(std::move(sub));
            }
        }
        if (mesh.positions.empty())
            return MakeError("LoadFbx: no mesh geometry");
        // Finite input components can still overflow the float differences that
        // GenerateTangents computes.
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
        {
            const auto first = mesh.indices[i];
            for (size_t corner = 1; corner < 3; ++corner)
            {
                const auto index = mesh.indices[i + corner];
                const auto edge  = mesh.positions[index] - mesh.positions[first];
                const auto uv    = mesh.texCoords0[index] - mesh.texCoords0[first];
                if (!std::isfinite(edge.x) || !std::isfinite(edge.y) || !std::isfinite(edge.z) ||
                    !std::isfinite(uv.x) || !std::isfinite(uv.y))
                    return MakeError("LoadFbx: invalid tangent input");
            }
        }
        mesh.tangents = GenerateTangents(mesh);
        for (const auto& tangent : mesh.tangents)
        {
            const auto length = glm::length(glm::vec3(tangent));
            if (!std::isfinite(tangent.x) || !std::isfinite(tangent.y) || !std::isfinite(tangent.z) ||
                !std::isfinite(tangent.w) || !std::isfinite(length) || length < 1e-12f)
                return MakeError("LoadFbx: invalid tangent");
        }
        // GenerateTangents uses the imported UVs. Flipping V reverses its bitangent, which
        // compensates the negative green channel of a DirectX normal map.
        if (options.directXNormalMaps != options.flipTexCoordY)
            for (auto& tangent : mesh.tangents)
                tangent.w = -tangent.w;
        mesh.attributes |= VertexAttribute::Tangent;
        mesh.ComputeBounds();
        out = std::move(mesh);
        return {};
    }
} // namespace pvw
#else
namespace pvw
{
    using namespace vrf;
    Expected<void> LoadFbx(std::string_view, Mesh&, const FbxImportOptions&)
    {
        return MakeError("LoadFbx: build with pvw_loader_fbx enabled");
    }
} // namespace pvw
#endif
