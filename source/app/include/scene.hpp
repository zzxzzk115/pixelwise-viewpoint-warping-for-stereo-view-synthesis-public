/*
 * A loaded scene: one uploaded GpuMesh, its textures, and a flat draw list of submeshes with
 * resolved materials.
 */
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include <vrf/asset/mesh.hpp>
#include <vrf/core/result.hpp>
#include <vrf/gpu/shader_library.hpp>
#include <vrf/gpu/upload.hpp>

#include "frustum.hpp"

namespace pvw
{
    // Material flags; they mirror the kUse* bits in gbuffer.slang.
    inline constexpr uint32_t kUseAlbedoTexture            = 1u << 0;
    inline constexpr uint32_t kUseMetallicTexture          = 1u << 1;
    inline constexpr uint32_t kUseRoughnessTexture         = 1u << 2;
    inline constexpr uint32_t kUseNormalTexture            = 1u << 3;
    inline constexpr uint32_t kUseAOTexture                = 1u << 4;
    inline constexpr uint32_t kUseEmissiveTexture          = 1u << 5;
    inline constexpr uint32_t kUseMetallicRoughnessTexture = 1u << 6;
    inline constexpr uint32_t kUnlitMaterial               = 1u << 7;
    inline constexpr uint32_t kUseSpecularTexture          = 1u << 8;
    inline constexpr uint32_t kUseSpecularColorTexture     = 1u << 9;
    inline constexpr uint32_t kUseCoatTexture              = 1u << 10;
    inline constexpr uint32_t kUseCoatRoughnessTexture     = 1u << 11;
    inline constexpr uint32_t kNormalMapRG                 = 1u << 12;

    // Push-constant block of the G-buffer and shadow passes (MeshConstants in gbuffer.slang).
    // Padded to 128 bytes, a multiple of 16: Metal rounds a struct with 16-byte-aligned members
    // up to that size and expects a binding as large.
    struct MeshConstants
    {
        glm::mat4 modelMatrix {1.0f};
        glm::vec4 baseColor {1.0f};
        float     emissiveFactorR {0.0f};
        float     metallicFactor {1.0f};
        float     roughnessFactor {1.0f};
        float     alphaCutoff {0.5f};
        // Low 16 bits: kUse*/kUnlit flags. High 16 bits: geometryId.
        uint32_t flagsGeometry {0};
        // OpenPBR specular and coat parameters. The defaults give plain metallic-roughness.
        float specularWeight {1.0f};
        float specularIor {1.5f};
        float coatWeight {0.0f};
        float coatRoughness {0.0f};
        float emissiveFactorG {0.0f};
        // KHR_materials_specular color factor, RGB UNORM8 (low 24 bits).
        uint32_t specularColorPacked {0x00FFFFFFu};
        float    emissiveFactorB {0.0f}; // brings the block to 128 bytes
    };
    static_assert(sizeof(MeshConstants) == 128);

    struct DrawItem
    {
        uint32_t indexOffset {0};
        uint32_t indexCount {0};
        int32_t  vertexOffset {0};
        uint32_t vertexCount {0}; // vertices in this submesh's range

        MeshConstants constants;
        bool          alphaMasking {false};
        bool          doubleSided {false};
        // World-space bounds of this submesh's vertex range, for frustum culling; part
        // transforms are baked into the vertices. Left invalid when the range is empty, and an
        // invalid box is treated as visible.
        Aabb bounds {};

        // Texture views of the material; null = no such texture.
        VriDescriptor* diffuse {nullptr};
        VriDescriptor* metallic {nullptr};
        VriDescriptor* roughness {nullptr};
        VriDescriptor* normal {nullptr};
        VriDescriptor* ao {nullptr};
        VriDescriptor* emissive {nullptr};
        VriDescriptor* metallicRoughness {nullptr};
        VriDescriptor* specular {nullptr};
        VriDescriptor* specularColor {nullptr};
        VriDescriptor* coat {nullptr};
        VriDescriptor* coatRoughness {nullptr};
    };

    // Which DrawItems a scene-geometry pass draws.
    struct DrawFilter
    {
        // Frustum to cull against; null draws everything. The camera frustum for the G-buffer,
        // the light frustum for the shadow pass. The passes copy the frustum, so the pointer
        // only needs to stay valid until addPass returns.
        const Frustum* cull {nullptr};
    };

    // One independently placed model of a merged scene. Its transform is baked into the
    // vertices before the shared vertex and index buffers are built.
    struct ScenePart
    {
        std::string gltfPath;
        glm::mat4   transform {1.0f};
        bool        orcaFbx {false};
    };

    // A scene as read from disk: the parts merged into one mesh, with decoded textures, before
    // anything is on the GPU.
    struct SceneSource
    {
        vrf::Mesh   mesh;
        std::string name; // paths of the parts, for the log
        // ORCA FBX scenes: a texture that cannot be uploaded is an error instead of a fallback.
        bool requireTextures {false};
    };

    class Scene
    {
    public:
        // All GPU handles are RAII types, so the defaulted destructor and moves suffice.
        ~Scene()                                 = default;
        Scene(Scene&& other) noexcept            = default;
        Scene& operator=(Scene&& other) noexcept = default;
        Scene(const Scene&)                      = delete;
        Scene& operator=(const Scene&)           = delete;

        [[nodiscard]] static vrf::Expected<Scene> load(vrf::RenderDevice&, const std::string& gltfPath);
        [[nodiscard]] static vrf::Expected<Scene> load(vrf::RenderDevice&, const std::vector<std::string>& gltfPaths);
        [[nodiscard]] static vrf::Expected<Scene> load(vrf::RenderDevice&, const std::vector<ScenePart>& parts);

        // The part of load() that reads and decodes the files. It uses no GPU object and may run
        // on a worker thread; `partsRead`, when given, counts the parts finished so far.
        [[nodiscard]] static vrf::Expected<SceneSource> read(const std::vector<ScenePart>& parts,
                                                             std::atomic<uint32_t>*        partsRead = nullptr);

        [[nodiscard]] const vrf::GpuMesh&             gpuMesh() const { return m_GpuMesh; }
        [[nodiscard]] const std::vector<DrawItem>&    drawItems() const { return m_DrawItems; }
        [[nodiscard]] const vrf::GpuVertexLayout&     vertexLayout() const { return m_GpuMesh.layout; }
        [[nodiscard]] std::vector<vrf::ShaderKeyword> vertexKeywords() const
        {
            return vrf::ShaderKeywordsForVertexLayout(m_GpuMesh.layout);
        }
        [[nodiscard]] glm::vec3 boundsMin() const { return m_BoundsMin; }
        [[nodiscard]] glm::vec3 boundsMax() const { return m_BoundsMax; }

        void setTransform(const glm::mat4& transform);

    private:
        friend class SceneUpload;
        Scene() = default;

        vrf::RenderDevice* m_Device {nullptr};

        vrf::GpuMesh                 m_GpuMesh {};
        std::vector<vrf::GpuTexture> m_Textures;
        std::vector<DrawItem>        m_DrawItems;
        glm::vec3                    m_BoundsMin {0.0f};
        glm::vec3                    m_BoundsMax {0.0f};

        // 1x1 fallbacks for absent textures. Every statically used binding needs a valid
        // descriptor; the flag bits keep the shader from sampling them.
        vrf::GpuTexture m_WhiteTexture {};
        vrf::GpuTexture m_FlatNormalTexture {};
    };

    // The part of Scene::load() that creates the GPU resources, split into steps so that the
    // frame loop can run between them. Runs on the thread that owns the device.
    class SceneUpload
    {
    public:
        SceneUpload(vrf::RenderDevice& device, SceneSource&& source);

        // The first call uploads the geometry; later calls upload textures until `budgetSeconds`
        // has elapsed, at least one per call. Returns true once everything is uploaded.
        [[nodiscard]] vrf::Expected<bool> step(double budgetSeconds);

        [[nodiscard]] uint32_t texturesUploaded() const noexcept { return static_cast<uint32_t>(m_NextTexture); }
        [[nodiscard]] uint32_t textureCount() const noexcept
        {
            return static_cast<uint32_t>(m_Source.mesh.textures.size());
        }

        // Resolves the materials into draw items and returns the scene. Call once, after step()
        // has returned true.
        [[nodiscard]] Scene finish();

    private:
        vrf::RenderDevice& m_Device;
        SceneSource        m_Source;
        Scene              m_Scene;
        bool               m_GeometryUploaded {false};
        size_t             m_NextTexture {0};
        // Texture bytes and image count per format, for the log.
        std::map<VriFormat, std::pair<uint64_t, uint32_t>> m_TextureBytes;
    };
} // namespace pvw
