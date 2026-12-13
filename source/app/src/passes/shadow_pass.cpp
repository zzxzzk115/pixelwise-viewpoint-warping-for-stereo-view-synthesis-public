// Shadow map of the directional light (D32F). The map is a persistent texture imported into the
// frame graph. It is redrawn only when the light matrix, the scene, the resolution or the
// drawScene flag changes, and a second request within the same graph returns the first handle.

#include "passes/shadow_pass.hpp"
#include "passes/pass_profiling.hpp"

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>
#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_import.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>

#include <glm/mat4x4.hpp>

#include "passes/shader_layout.hpp"

namespace pvw
{
    namespace
    {
        // The depth attachment is sampled directly, with a comparison sampler, by deferred
        // lighting.
        constexpr VriFormat kShadowFormat = VriFormat_D32_SFLOAT;
    } // namespace

    // With drawScene false the pass only clears the map to 1.
    FrameGraphResource ShadowPass::addPass(FrameGraph&           fg,
                                           FrameGraphBlackboard& blackboard,
                                           const Scene&          scene,
                                           const vrf::Extent2D   resolution,
                                           const glm::mat4&      lightSpace,
                                           const uint64_t        graphSerial,
                                           const bool            drawScene,
                                           const DrawFilter&     filter)
    {
        if (m_LastGraph == &fg && m_LastSerial == graphSerial && m_LastHandle >= 0)
            return m_LastHandle;

        if (m_Cached && (m_CachedExtent.width != resolution.width || m_CachedExtent.height != resolution.height))
            m_CachedValid = false;
        if (!m_Cached || m_CachedExtent.width != resolution.width || m_CachedExtent.height != resolution.height)
        {
            auto created = vrf::fg::Texture::Create(
                m_Device,
                {.extent = resolution,
                 .format = kShadowFormat,
                 .usage  = VriTextureUsage_DepthStencilAttachment | VriTextureUsage_ShaderResource});
            if (!created)
            {
                vrf::LogError("ShadowPass: failed to create the shadow map");
                return {};
            }
            m_Cached       = std::move(*created);
            m_CachedExtent = resolution;
            m_CachedValid  = false;
        }

        const bool dirty = !m_CachedValid || m_CachedLightSpace != lightSpace || m_CachedScene != &scene ||
                           m_CachedDrawScene != drawScene;

        const auto imported = vrf::fg::importTexture(fg, "ShadowMap", &m_Cached);
        m_LastGraph         = &fg;
        m_LastSerial        = graphSerial;
        if (!dirty)
        {
            m_LastHandle = imported;
            return imported;
        }
        m_CachedLightSpace = lightSpace;
        m_CachedScene      = &scene;
        m_CachedDrawScene  = drawScene;
        m_CachedValid      = true;

        const auto shadowBlock = blackboard.get<ShadowData>().shadowBlock;

        struct Data
        {
            FrameGraphResource shadowMap;
        };

        // Frame-graph reads are declared once for all pipeline variants. The VTX_HAS_* keywords
        // change vertex inputs only, not descriptor bindings.
        const auto vsBase = m_Shaders.resolve("reference/shadow", vrf::ShaderStage::Vertex);
        if (!vsBase)
        {
            vrf::LogError("reference/shadow: {}", vsBase.error().message);
            return {};
        }

        const auto& data = addProfiledPass<Data>(
            fg,
            "ShadowPass",
            [&](FrameGraph::Builder& builder, Data& d) {
                builder.read(shadowBlock, shaderVar(*vsBase, "u_Shadow"));
                d.shadowMap = builder.write(imported,
                                            vrf::fg::Attachment {
                                                .imageAspect = vrf::fg::ImageAspect::Depth,
                                                .clearValue  = vrf::fg::ClearValue::One,
                                            });
            },
            // The frustum is captured by value because the pass executes after the caller returns.
            [this, &scene, drawScene, cull = (filter.cull != nullptr ? *filter.cull : Frustum {})](
                const Data&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                // shadow.slang reads position, and colour and UV only in its alpha-masked variant.
                std::vector<vrf::ShaderKeyword> shadowKeywords;
                for (const auto& keyword : scene.vertexKeywords())
                    if (keyword.name == "VTX_HAS_COLOR" || keyword.name == "VTX_HAS_UV0")
                        shadowKeywords.push_back(keyword);

                rc.BeginRendering();
                if (!drawScene)
                {
                    rc.EndRendering();
                    return;
                }

                const auto&                  gpuMesh = scene.gpuMesh();
                const VriVertexBufferBinding vertexBinding {gpuMesh.vertexBuffer, 0};
                rc.device.Core().CmdSetVertexBuffers(rc.cmd, 0, &vertexBinding, 1);
                rc.device.Core().CmdSetIndexBuffer(rc.cmd, gpuMesh.indexBuffer, 0, gpuMesh.indexType);

                const vrf::fg::PassPipeline* boundPipeline = nullptr;
                // Descriptor sets are bound against a pipeline layout, so the material set is bound
                // again after every pipeline switch.
                VriDescriptor* boundMaterialDiffuse = nullptr;
                bool           rebindMaterial       = true;
                for (const auto& item : scene.drawItems())
                {
                    // Culled against the light frustum: a caster outside the camera view can still
                    // cast a shadow into it.
                    if (!cull.Intersects(TransformAabb(item.bounds, item.constants.modelMatrix)))
                        continue;

                    auto keywords = shadowKeywords;
                    keywords.push_back({"ALPHA_MASKING", item.alphaMasking ? 1u : 0u});

                    const PipelineKey key {keywords, &scene.vertexLayout(), item.alphaMasking, item.doubleSided};
                    const auto&       pipeline = getPipeline(key);
                    if (!pipeline)
                    {
                        continue;
                    }
                    if (boundPipeline != &pipeline)
                    {
                        rc.device.Core().CmdSetPipelineLayout(rc.cmd, pipeline.layout->handle);
                        rc.device.Core().CmdSetPipeline(rc.cmd, pipeline.pipeline);
                        rc.BindSingleDescriptorSet(pipeline, 0); // light-space matrix (set 0)
                        boundPipeline  = &pipeline;
                        rebindMaterial = true;
                    }
                    rc.device.Core().CmdSetConstants(rc.cmd, 0, &item.constants, sizeof(item.constants));

                    // BindSingleDescriptorSet allocates and writes a descriptor set per call, so it
                    // is skipped while the material is unchanged.
                    if (boundMaterialDiffuse != item.diffuse || rebindMaterial)
                    {
                        auto& materialSet = rc.resourceSet[1];
                        materialSet[0]    = vrf::fg::bindings::RawDescriptor {item.diffuse};
                        materialSet[1]    = vrf::fg::bindings::SeparateSampler {rc.samplers["anisotropicRepeat"]};
                        rc.BindSingleDescriptorSet(pipeline, 1);
                        boundMaterialDiffuse = item.diffuse;
                        rebindMaterial       = false;
                    }

                    const VriDrawIndexedDesc draw {
                        .indexNum     = item.indexCount,
                        .instanceNum  = 1,
                        .baseIndex    = item.indexOffset,
                        .vertexOffset = item.vertexOffset,
                    };
                    rc.device.Core().CmdDrawIndexed(rc.cmd, &draw);
                }

                rc.EndRendering();
                rc.resourceSet.clear();
            });

        m_LastHandle = data.shadowMap;
        return data.shadowMap;
    }

    vrf::fg::PassPipeline ShadowPass::createPipeline(const PipelineKey& key) const
    {
        auto vs = m_Shaders.resolve("reference/shadow", vrf::ShaderStage::Vertex, key.keywords);
        auto fs = m_Shaders.resolve("reference/shadow", vrf::ShaderStage::Fragment, key.keywords);
        if (!vs || !fs)
        {
            vrf::LogError("ShadowPass: shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        auto layoutInfo = buildLayoutFromReflection(m_Device,
                                                    "ShadowPass",
                                                    {&*vs, &*fs},
                                                    VriShaderStage_Vertex | VriShaderStage_Fragment,
                                                    sizeof(MeshConstants));
        if (!layoutInfo)
            return {};

        // One interleaved vertex stream. Only the attributes this variant declares are exposed, in
        // the order of the vertex layout, which is the order shadow.slang declares them.
        vrf::GraphicsPipelineBuilder builder;
        builder.AddVertexStream(key.layout->stride);
        for (const vrf::GpuVertexAttribute& a : key.layout->attributes)
        {
            const bool maskedOnly =
                a.attribute == vrf::VertexAttribute::Color || a.attribute == vrf::VertexAttribute::TexCoord0;
            if (a.attribute == vrf::VertexAttribute::Position || (key.alphaMasking && maskedOnly))
                builder.AddVertexAttribute(a.format, a.offset);
        }

        auto pipeline = builder.SetPipelineLayout(layoutInfo->handle)
                            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                            .SetTopology(VriPrimitiveTopology_TriangleList)
                            // Same culling as the G-buffer pass. The depth bias is applied at
                            // lookup, not here.
                            .SetCullMode(key.doubleSided ? VriCullMode_None : VriCullMode_Back)
                            .SetDepthStencilFormat(kShadowFormat)
                            .SetDepthTest(true, true)
                            .Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("ShadowPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false};
    }
} // namespace pvw
