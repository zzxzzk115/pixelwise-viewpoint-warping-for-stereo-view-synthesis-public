// G-buffer pass of the reference view. Rasterizes the scene into albedo, normal and emissive
// (RGBA16F), metallic/roughness/AO and coat/specular parameters (RGBA8), a geometry identifier
// (R32_UINT, 0 = sky) and depth (D32F, cleared to 1). Area-light quads are drawn into the same
// targets with a second pipeline.

#include "passes/gbuffer_pass.hpp"
#include "passes/pass_profiling.hpp"

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>

#include "passes/shader_layout.hpp"

namespace pvw
{
    namespace
    {
        constexpr VriFormat kColorFormat      = VriFormat_RGBA16_SFLOAT;
        constexpr VriFormat kMrAoFormat       = VriFormat_RGBA8_UNORM;
        constexpr VriFormat kVisibilityFormat = VriFormat_R32_UINT;
        constexpr VriFormat kDepthFormat      = VriFormat_D32_SFLOAT;
    } // namespace

    GBufferPass::~GBufferPass()
    {
        if (m_AreaLightPipeline.pipeline)
            m_Device.Core().DestroyPipeline(m_AreaLightPipeline.pipeline);
        if (m_AreaLightPipeline.layout && m_AreaLightPipeline.layout.use_count() == 1 &&
            m_AreaLightPipeline.layout->handle)
        {
            m_Device.Core().DestroyPipelineLayout(m_AreaLightPipeline.layout->handle);
        }
    }

    void GBufferPass::addPass(FrameGraph&           fg,
                              FrameGraphBlackboard& blackboard,
                              const Scene&          scene,
                              const vrf::Extent2D   extent,
                              const DrawFilter&     filter)
    {
        const auto cameraBlock = blackboard.get<CameraData>().cameraBlock;
        const auto lightBlock  = blackboard.get<LightData>().lightBlock;

        // u_LightBlock is not declared by reference/gbuffer; it belongs to the area-light
        // pipeline that draws in the same pass from its own layout.
        const auto vsBase = m_Shaders.resolve("reference/gbuffer", vrf::ShaderStage::Vertex);
        const auto areaVs = m_Shaders.resolve("reference/area_light_debug", vrf::ShaderStage::Vertex);
        if (!vsBase || !areaVs)
        {
            vrf::LogError("GBufferPass: shader resolve failed: {}",
                          (!vsBase ? vsBase.error() : areaVs.error()).message);
            return;
        }

        blackboard.add<GBufferData>() = addProfiledPass<GBufferData>(
            fg,
            "GBufferPass",
            [&](FrameGraph::Builder& builder, GBufferData& data) {
                builder.read(cameraBlock, shaderVar(*vsBase, "u_Camera"));
                builder.read(lightBlock, shaderVar(*areaVs, "u_LightBlock"));

                const auto create = [&](const char* name, const VriFormat format) {
                    return builder.create<vrf::fg::FrameGraphTexture>(
                        name,
                        {.extent = extent,
                         .format = format,
                         .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                };
                data.albedo              = create("GAlbedo", kColorFormat);
                data.normal              = create("GNormal", kColorFormat);
                data.emissive            = create("GEmissive", kColorFormat);
                data.metallicRoughnessAO = create("GMetallicRoughnessAO", kMrAoFormat);
                data.coatSpec            = create("GCoatSpec", kMrAoFormat); // OpenPBR specular/coat params
                data.visibility          = create("GVisibility", kVisibilityFormat);
                data.depth               = builder.create<vrf::fg::FrameGraphTexture>(
                    "GDepth",
                    {.extent = extent,
                                   .format = kDepthFormat,
                                   .usage  = VriTextureUsage_DepthStencilAttachment | VriTextureUsage_ShaderResource |
                                            VriTextureUsage_TransferSrc});

                const auto writeColor = [&](FrameGraphResource resource, const uint32_t index) {
                    return builder.write(resource,
                                         vrf::fg::Attachment {
                                             .index       = index,
                                             .imageAspect = vrf::fg::ImageAspect::Color,
                                             .clearValue  = vrf::fg::ClearValue::TransparentBlack,
                                         });
                };
                data.albedo              = writeColor(data.albedo, 0);
                data.normal              = writeColor(data.normal, 1);
                data.emissive            = writeColor(data.emissive, 2);
                data.metallicRoughnessAO = writeColor(data.metallicRoughnessAO, 3);
                data.coatSpec            = writeColor(data.coatSpec, 4);
                data.visibility          = writeColor(data.visibility, 5);
                data.depth               = builder.write(data.depth,
                                           vrf::fg::Attachment {
                                                             .imageAspect = vrf::fg::ImageAspect::Depth,
                                                             .clearValue  = vrf::fg::ClearValue::One,
                                           });
            },
            // The frustum is captured by value because the pass executes after the caller returns.
            // A default-constructed Frustum intersects everything, which disables culling.
            [this, &scene, cull = (filter.cull != nullptr ? *filter.cull : Frustum {})](
                const GBufferData&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                const auto baseKeywords = scene.vertexKeywords();

                rc.BeginRendering();

                const auto&                  gpuMesh = scene.gpuMesh();
                const VriVertexBufferBinding vertexBinding {gpuMesh.vertexBuffer, 0};
                rc.device.Core().CmdSetVertexBuffers(rc.cmd, 0, &vertexBinding, 1);
                rc.device.Core().CmdSetIndexBuffer(rc.cmd, gpuMesh.indexBuffer, 0, gpuMesh.indexType);

                // Descriptor sets are bound against a pipeline layout, so the material set is bound
                // again after every pipeline switch.
                struct MaterialKey
                {
                    VriDescriptor* diffuse;
                    VriDescriptor* metallic;
                    VriDescriptor* roughness;
                    VriDescriptor* normal;
                    VriDescriptor* ao;
                    VriDescriptor* emissive;
                    VriDescriptor* metallicRoughness;
                    VriDescriptor* specular;
                    VriDescriptor* specularColor;
                    VriDescriptor* coat;
                    VriDescriptor* coatRoughness;

                    bool operator==(const MaterialKey&) const = default;
                };

                const vrf::fg::PassPipeline* boundPipeline = nullptr;
                MaterialKey                  boundMaterial {};
                bool                         rebindMaterial = true;
                for (const auto& item : scene.drawItems())
                {
                    if (!cull.Intersects(TransformAabb(item.bounds, item.constants.modelMatrix)))
                        continue;

                    auto keywords = baseKeywords;
                    keywords.push_back({"ALPHA_MASKING", item.alphaMasking ? 1u : 0u});

                    const PipelineKey key {keywords, &scene.vertexLayout(), item.doubleSided};
                    const auto&       pipeline = getPipeline(key);
                    if (!pipeline)
                    {
                        continue;
                    }

                    if (boundPipeline != &pipeline)
                    {
                        rc.device.Core().CmdSetPipelineLayout(rc.cmd, pipeline.layout->handle);
                        rc.device.Core().CmdSetPipeline(rc.cmd, pipeline.pipeline);
                        rc.BindSingleDescriptorSet(pipeline, 0); // camera block
                        boundPipeline  = &pipeline;
                        rebindMaterial = true;
                    }

                    rc.device.Core().CmdSetConstants(rc.cmd, 0, &item.constants, sizeof(item.constants));

                    // BindSingleDescriptorSet allocates and writes a descriptor set per call, so it
                    // is skipped while the material is unchanged.
                    const MaterialKey materialKey {item.diffuse,
                                                   item.metallic,
                                                   item.roughness,
                                                   item.normal,
                                                   item.ao,
                                                   item.emissive,
                                                   item.metallicRoughness,
                                                   item.specular,
                                                   item.specularColor,
                                                   item.coat,
                                                   item.coatRoughness};
                    if (rebindMaterial || materialKey != boundMaterial)
                    {
                        auto& materialSet = rc.resourceSet[1];
                        materialSet[0]    = vrf::fg::bindings::RawDescriptor {item.diffuse};
                        materialSet[1]    = vrf::fg::bindings::RawDescriptor {item.metallic};
                        materialSet[2]    = vrf::fg::bindings::RawDescriptor {item.roughness};
                        materialSet[3]    = vrf::fg::bindings::RawDescriptor {item.normal};
                        materialSet[4]    = vrf::fg::bindings::RawDescriptor {item.ao};
                        materialSet[5]    = vrf::fg::bindings::RawDescriptor {item.emissive};
                        materialSet[6]    = vrf::fg::bindings::RawDescriptor {item.metallicRoughness};
                        materialSet[7]    = vrf::fg::bindings::SeparateSampler {rc.samplers["anisotropicRepeat"]};
                        materialSet[8]    = vrf::fg::bindings::RawDescriptor {item.specular};
                        materialSet[9]    = vrf::fg::bindings::RawDescriptor {item.specularColor};
                        materialSet[10]   = vrf::fg::bindings::RawDescriptor {item.coat};
                        materialSet[11]   = vrf::fg::bindings::RawDescriptor {item.coatRoughness};
                        rc.BindSingleDescriptorSet(pipeline, 1);
                        boundMaterial  = materialKey;
                        rebindMaterial = false;
                    }

                    const VriDrawIndexedDesc draw {
                        .indexNum     = item.indexCount,
                        .instanceNum  = 1,
                        .baseIndex    = item.indexOffset,
                        .vertexOffset = item.vertexOffset,
                    };
                    rc.device.Core().CmdDrawIndexed(rc.cmd, &draw);
                }

                // Area lights: six vertices per light slot. The vertex stage builds the quads from
                // the light block.
                if (!m_AreaLightPipeline)
                    m_AreaLightPipeline = createAreaLightPipeline();
                if (m_AreaLightPipeline)
                {
                    rc.device.Core().CmdSetPipelineLayout(rc.cmd, m_AreaLightPipeline.layout->handle);
                    rc.device.Core().CmdSetPipeline(rc.cmd, m_AreaLightPipeline.pipeline);
                    rc.BindSingleDescriptorSet(m_AreaLightPipeline, 0);
                    const VriDrawDesc draw {
                        .vertexNum   = 6u * static_cast<uint32_t>(kMaxAreaLights),
                        .instanceNum = 1,
                    };
                    rc.device.Core().CmdDraw(rc.cmd, &draw);
                }

                rc.EndRendering();
                rc.resourceSet.clear();
            });
    }

    vrf::fg::PassPipeline GBufferPass::createPipeline(const PipelineKey& key) const
    {
        auto vs = m_Shaders.resolve("reference/gbuffer", vrf::ShaderStage::Vertex, key.keywords);
        auto fs = m_Shaders.resolve("reference/gbuffer", vrf::ShaderStage::Fragment, key.keywords);
        if (!vs || !fs)
        {
            vrf::LogError("GBufferPass: shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        auto layoutInfo = buildLayoutFromReflection(m_Device,
                                                    "GBufferPass",
                                                    {&*vs, &*fs},
                                                    VriShaderStage_Vertex | VriShaderStage_Fragment,
                                                    sizeof(MeshConstants));
        if (!layoutInfo)
            return {};

        auto pipeline = vrf::GraphicsPipelineBuilder {}
                            .SetPipelineLayout(layoutInfo->handle)
                            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                            .AddVertexLayout(*key.layout)
                            .SetTopology(VriPrimitiveTopology_TriangleList)
                            .SetCullMode(key.doubleSided ? VriCullMode_None : VriCullMode_Back)
                            .AddColorAttachment(kColorFormat)
                            .AddColorAttachment(kColorFormat)
                            .AddColorAttachment(kColorFormat)
                            .AddColorAttachment(kMrAoFormat)
                            .AddColorAttachment(kMrAoFormat) // GCoatSpec
                            .AddColorAttachment(kVisibilityFormat)
                            .SetDepthStencilFormat(kDepthFormat)
                            .SetDepthTest(true, true, VriCompareOp_LessOrEqual)
                            .Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("GBufferPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false};
    }

    vrf::fg::PassPipeline GBufferPass::createAreaLightPipeline() const
    {
        auto vs = m_Shaders.resolve("reference/area_light_debug", vrf::ShaderStage::Vertex);
        auto fs = m_Shaders.resolve("reference/area_light_debug", vrf::ShaderStage::Fragment);
        if (!vs || !fs)
        {
            vrf::LogError("GBufferPass: area-light shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        auto layoutInfo = buildLayoutFromReflection(
            m_Device, "GBufferPass.areaLight", {&*vs, &*fs}, VriShaderStage_Vertex | VriShaderStage_Fragment, 0);
        if (!layoutInfo)
            return {};

        auto pipeline = vrf::GraphicsPipelineBuilder {}
                            .SetPipelineLayout(layoutInfo->handle)
                            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                            .SetTopology(VriPrimitiveTopology_TriangleList)
                            .SetCullMode(VriCullMode_None)
                            .AddColorAttachment(kColorFormat)
                            .AddColorAttachment(kColorFormat)
                            .AddColorAttachment(kColorFormat)
                            .AddColorAttachment(kMrAoFormat)
                            .AddColorAttachment(kMrAoFormat)
                            .AddColorAttachment(kVisibilityFormat)
                            .SetDepthStencilFormat(kDepthFormat)
                            .SetDepthTest(true, true)
                            .Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("GBufferPass: area-light pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false};
    }
} // namespace pvw
