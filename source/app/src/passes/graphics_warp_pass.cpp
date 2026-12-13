// Graphics-based (mesh) warping, the raster baseline of the evaluation (Sec. VI).
//
// A regular grid over the source image is drawn as indexed triangle strips without a vertex
// buffer. The vertex stage places each grid vertex by the forward projection of its source
// depth, the geometry stage classifies triangles whose longest edge exceeds a threshold as
// disocclusions, and the depth test resolves visibility. The output uses the same alpha
// encoding as the compute warp, so pull-push inpainting serves both.

#include "passes/graphics_warp_pass.hpp"
#include "passes/pass_helpers.hpp"
#include "passes/pass_profiling.hpp"

#include <cassert>
#include <cstring>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>
#include <vrf/gpu/upload.hpp>

#include "passes/shader_layout.hpp"

namespace pvw
{
    // Depth attachment that resolves overlapping warped triangles. The compute warp uses an atomic
    // minimum on the payload instead.
    namespace
    {
        constexpr VriFormat kGraphicsWarpDepthFormat = VriFormat_D32_SFLOAT;
    } // namespace

    GraphicsWarpPass::~GraphicsWarpPass()
    {
        // Precondition: the device is idle, so no frame in flight references these buffers.
        for (const auto& retired : m_RetiredIndexBuffers)
        {
            m_Device.Core().DestroyBuffer(retired.buffer);
        }
        if (m_IndexBuffer)
        {
            m_Device.Core().DestroyBuffer(m_IndexBuffer);
        }
    }

    // Builds the index buffer of the grid: one triangle strip per grid row, separated by the
    // primitive-restart index 0xFFFFFFFF. Vertex positions are derived from the vertex index.
    void GraphicsWarpPass::createOrUpdateImageMesh(const vrf::Extent2D imageExtent, const uint32_t gridSize)
    {
        m_MeshValid = false;

        // Vertex counts: ceil((extent - 1) / gridSize) cells per axis plus one, so the last cell
        // reaches the last source pixel. gridCells() in warp_grid.slang computes the same counts.
        const uint32_t width  = (imageExtent.width + gridSize - 2) / gridSize + 1;
        const uint32_t height = (imageExtent.height + gridSize - 2) / gridSize + 1;
        if (width < 2 || height < 2)
        {
            vrf::LogError("GraphicsWarpPass: grid {}x{} too small for gridSize {}", width, height, gridSize);
            m_IndexCount = 0;
            return;
        }

        const uint32_t strips                    = height - 1;
        const uint32_t indexExceptPrimitiveCount = strips * (2 * width);
        const uint32_t primitiveRestartCount     = strips - 1;
        const uint32_t indexCount                = indexExceptPrimitiveCount + primitiveRestartCount;

        std::vector<uint32_t> indices;
        indices.reserve(indexCount);
        for (uint32_t i = 0; i < indexExceptPrimitiveCount; ++i)
        {
            if (i > 0 && i % (width * 2) == 0)
            {
                indices.push_back(0xFFFFFFFFu); // strip break between rows
            }
            indices.push_back(i % 2 == 0 ? i / 2 : i / 2 + width);
        }
        assert(indices.size() == indexCount);

        if (m_IndexBuffer)
        {
            constexpr uint32_t kRetireFrames = 4; // exceeds the number of frames in flight
            m_RetiredIndexBuffers.push_back({m_IndexBuffer, kRetireFrames});
            m_IndexBuffer = nullptr;
        }

        const VriCoreInterface& core = m_Device.Core();
        const uint64_t          size = indices.size() * sizeof(uint32_t);

        const VriBufferDesc deviceDesc {
            .size           = size,
            .usage          = VriBufferUsage_IndexBuffer | VriBufferUsage_TransferDst,
            .memoryLocation = VriMemoryLocation_Device,
        };
        if (!vrf::Succeeded(core.CreateBuffer(m_Device.Handle(), &deviceDesc, &m_IndexBuffer)))
        {
            vrf::LogError("GraphicsWarpPass: index buffer creation failed");
            m_IndexBuffer = nullptr;
            m_IndexCount  = 0;
            return;
        }

        const VriBufferDesc stagingDesc {
            .size           = size,
            .usage          = VriBufferUsage_TransferSrc,
            .memoryLocation = VriMemoryLocation_HostUpload,
        };
        VriBuffer* staging {nullptr};
        if (!vrf::Succeeded(core.CreateBuffer(m_Device.Handle(), &stagingDesc, &staging)))
        {
            vrf::LogError("GraphicsWarpPass: index staging buffer creation failed");
            core.DestroyBuffer(m_IndexBuffer);
            m_IndexBuffer = nullptr;
            m_IndexCount  = 0;
            return;
        }
        if (void* mapped = core.MapBuffer(staging, 0, size))
        {
            std::memcpy(mapped, indices.data(), size);
            core.UnmapBuffer(staging);
        }

        vrf::ImmediateSubmit(m_Device, [&](VriCommandBuffer* cmd) {
            const VriBufferCopyDesc copy {.size = size};
            core.CmdCopyBuffer(cmd, m_IndexBuffer, staging, &copy);
            const VriBufferBarrierDesc barrier {
                .buffer = m_IndexBuffer,
                .before = {VriAccess_CopyDestinationWrite, VriPipelineStage_Transfer},
                .after  = {VriAccess_IndexBufferRead, VriPipelineStage_VertexInput},
            };
            const VriBarrierGroupDesc group {.buffers = &barrier, .bufferNum = 1};
            core.CmdBarrier(cmd, &group);
        });
        core.DestroyBuffer(staging);

        m_IndexCount = indexCount;
        m_MeshValid  = true;
        vrf::LogInfo("GraphicsWarpPass: grid {}x{} (gridSize {}, triangle strip), {} indices",
                     width,
                     height,
                     gridSize,
                     indexCount);
    }

    // Reads the source colour and depth and the warp block. Writes GraphicsWarped (RGBA16F, target
    // extent) and a D32F depth attachment. The grid mesh is rebuilt when the source extent or the
    // grid size changes; a replaced index buffer is destroyed a few frames later.
    GraphicsWarpData GraphicsWarpPass::addPass(FrameGraph&                 fg,
                                               FrameGraphBlackboard&       blackboard,
                                               const FrameGraphResource    color,
                                               const FrameGraphResource    depth,
                                               const vrf::Extent2D         targetExtent,
                                               const GraphicsWarpSettings& settings)
    {
        const auto colorDesc = fg.getDescriptor<vrf::fg::FrameGraphTexture>(color);
        const auto srcExtent = colorDesc.extent;
        const auto gridSize  = std::max(settings.gridSize, 1u);

        for (auto it = m_RetiredIndexBuffers.begin(); it != m_RetiredIndexBuffers.end();)
        {
            if (it->framesLeft == 0)
            {
                m_Device.Core().DestroyBuffer(it->buffer);
                it = m_RetiredIndexBuffers.erase(it);
            }
            else
            {
                --it->framesLeft;
                ++it;
            }
        }

        if (m_ImageWidth != srcExtent.width || m_ImageHeight != srcExtent.height || m_GridSize != gridSize)
        {
            m_ImageWidth  = srcExtent.width;
            m_ImageHeight = srcExtent.height;
            m_GridSize    = gridSize;
            createOrUpdateImageMesh(srcExtent, gridSize);
        }

        const auto warpBlock = blackboard.get<WarpUniformData>().warpMatrixBlock;

        const PipelineDesc desc {kWarpedFormat, settings.depthAware};
        const auto         vs = m_Shaders.resolve("warp/warp_grid", vrf::ShaderStage::Vertex, keywordsFor(desc));
        if (!vs)
        {
            vrf::LogError("GraphicsWarpPass: {}", vs.error().message);
            return {};
        }
        // The sampler location is taken from the fragment stage of the same variant.
        const auto fs = m_Shaders.resolve("warp/warp_grid", vrf::ShaderStage::Fragment, keywordsFor(desc));
        if (!fs)
        {
            vrf::LogError("GraphicsWarpPass: {}", fs.error().message);
            return {};
        }

        return addProfiledPass<GraphicsWarpData>(
            fg,
            "GraphicsWarpPass",
            [&](FrameGraph::Builder& builder, GraphicsWarpData& data) {
                builder.read(warpBlock, shaderVar(*vs, "u_Warp"));
                builder.read(color,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*vs, "t_Color"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });
                builder.read(depth,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*vs, "t_Depth"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Depth,
                             });

                data.warped = builder.create<vrf::fg::FrameGraphTexture>(
                    "GraphicsWarped",
                    {.extent = targetExtent,
                     .format = kWarpedFormat,
                     .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                data.warped = builder.write(data.warped,
                                            vrf::fg::Attachment {
                                                .index       = 0,
                                                .imageAspect = vrf::fg::ImageAspect::Color,
                                                // Uncovered pixels are holes: alpha 1 is the hole
                                                // value of the pull-push encoding, alpha 0 a valid
                                                // sample at the near plane.
                                                .clearValue = vrf::fg::ClearValue::OpaqueBlack,
                                            });

                data.depth = builder.create<vrf::fg::FrameGraphTexture>(
                    "GraphicsWarpedDepth",
                    {.extent = targetExtent,
                     .format = kGraphicsWarpDepthFormat,
                     .usage  = VriTextureUsage_DepthStencilAttachment | VriTextureUsage_ShaderResource});
                data.depth = builder.write(data.depth,
                                           vrf::fg::Attachment {
                                               .imageAspect = vrf::fg::ImageAspect::Depth,
                                               .clearValue  = vrf::fg::ClearValue::One,
                                           });
            },
            [this, settings, gridSize, desc, targetExtent, sampler = shaderVar(*fs, "s_Linear").location](
                const GraphicsWarpData&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                if (!m_IndexBuffer || m_IndexCount == 0 || !m_MeshValid)
                {
                    return;
                }

                const auto& pipeline = getPipeline(desc);
                if (!pipeline)
                {
                    return;
                }

                // Set before BindPipeline, which commits the descriptor set. Linear filtering,
                // because interpolated source coordinates fall between texel centres.
                rc.SetSampler(sampler.set, sampler.binding, rc.samplers["linearClamp"]);
                rc.BeginRendering();
                rc.BindPipeline(pipeline);

                rc.device.Core().CmdSetIndexBuffer(rc.cmd, m_IndexBuffer, 0, VriIndexType_UInt32);

                // gridSize: source pixels per grid cell. sideLenThreshold: longest edge, in target
                // NDC, that a warped triangle may have before it counts as a disocclusion.
                // skyAware: non-zero when a skybox is rendered.
                struct PushConstants
                {
                    int      gridSize;
                    float    sideLenThreshold;
                    int32_t  targetWidth;
                    int32_t  targetHeight;
                    uint32_t skyAware;
                } pushConstants {static_cast<int>(gridSize),
                                 settings.sideLenThreshold,
                                 static_cast<int32_t>(targetExtent.width),
                                 static_cast<int32_t>(targetExtent.height),
                                 settings.skyAware};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pushConstants, sizeof(pushConstants));

                const VriDrawIndexedDesc draw {.indexNum = m_IndexCount, .instanceNum = 1};
                rc.device.Core().CmdDrawIndexed(rc.cmd, &draw);

                rc.EndRendering();
            });
    }

    // Keywords shared by addPass, which looks bindings up by name, and createPipeline, which
    // derives the layout. Both use the same shader variant.
    std::vector<vrf::ShaderKeyword> GraphicsWarpPass::keywordsFor(const PipelineDesc& desc)
    {
        return {
            {"USE_DEPTH_AWARE", desc.depthAware ? 1u : 0u},
        };
    }

    vrf::fg::PassPipeline GraphicsWarpPass::createPipeline(const PipelineDesc& desc) const
    {
        const VriFormat                       colorFormat = desc.colorFormat;
        const std::vector<vrf::ShaderKeyword> keywords    = keywordsFor(desc);

        auto vs = m_Shaders.resolve("warp/warp_grid", vrf::ShaderStage::Vertex, keywords);
        auto gs = m_Shaders.resolve("warp/warp_grid", vrf::ShaderStage::Geometry, keywords);
        auto fs = m_Shaders.resolve("warp/warp_grid", vrf::ShaderStage::Fragment, keywords);
        if (!vs || !gs || !fs)
        {
            vrf::LogError("GraphicsWarpPass: {}", (!vs ? vs.error() : (!gs ? gs.error() : fs.error())).message);
            return {};
        }

        const auto stages = VriShaderStage_Vertex | VriShaderStage_Geometry | VriShaderStage_Fragment;

        auto layout = buildLayoutFromReflection(m_Device,
                                                "GraphicsWarpPass",
                                                {&*vs, &*gs, &*fs},
                                                stages,
                                                sizeof(int) + sizeof(float) + 2 * sizeof(int32_t) + sizeof(uint32_t));
        if (!layout)
        {
            return {};
        }

        vrf::GraphicsPipelineBuilder builder;
        builder.SetPipelineLayout(layout->handle)
            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
            .AddShader(VriShaderStage_Geometry, gs->spirv, gs->spirvSize, gs->entryPoint.c_str())
            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
            .SetCullMode(VriCullMode_Back)
            .SetPolygonMode(VriPolygonMode_Fill)
            .SetDepthTest(true, true, VriCompareOp_Less)
            .SetDepthStencilFormat(kGraphicsWarpDepthFormat)
            .AddColorAttachment(colorFormat)
            // Primitive restart separates the strips of consecutive grid rows.
            .SetTopology(VriPrimitiveTopology_TriangleStrip)
            .SetPrimitiveRestart(true);

        auto pipeline = builder.Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("GraphicsWarpPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layout), false};
    }

    // Hole mask of the mesh warp, derived from the alpha of the warped image: R8_UNORM, 1 where
    // alpha > 0.5. Compute pass over the target extent. Push constants: target size.
    vrf::fg::PassPipeline GraphicsHoleMaskPass::createPipeline(const PipelineDesc&) const
    {
        auto shader = m_Shaders.resolve("warp/hole_mask_alpha", vrf::ShaderStage::Compute);
        if (!shader)
        {
            vrf::LogError("GraphicsHoleMaskPass: {}", shader.error().message);
            return {};
        }
        auto layout = buildLayoutFromReflection(
            m_Device, "GraphicsHoleMask", {&*shader}, VriShaderStage_Compute, sizeof(glm::ivec2));
        return makeComputePipeline(m_Device, *shader, std::move(layout));
    }

    FrameGraphResource
    GraphicsHoleMaskPass::addPass(FrameGraph& fg, const FrameGraphResource warped, const vrf::Extent2D extent)
    {
        const auto cs = m_Shaders.resolve("warp/hole_mask_alpha", vrf::ShaderStage::Compute);
        if (!cs)
        {
            vrf::LogError("GraphicsHoleMaskPass: {}", cs.error().message);
            return -1;
        }

        struct Data
        {
            FrameGraphResource mask {-1};
        };
        return addProfiledPass<Data>(
                   fg,
                   "GraphicsHoleMaskPass",
                   [&](FrameGraph::Builder& builder, Data& data) {
                       builder.read(warped,
                                    vrf::fg::TextureRead {
                                        .binding     = shaderVar(*cs, "t_Warped"),
                                        .type        = vrf::fg::TextureRead::Type::SampledImage,
                                        .imageAspect = vrf::fg::ImageAspect::Color,
                                    });
                       data.mask = builder.create<vrf::fg::FrameGraphTexture>(
                           "GraphicsWarpHoleMask",
                           {.extent = extent,
                            .format = VriFormat_R8_UNORM,
                            .usage  = VriTextureUsage_ShaderResourceStorage | VriTextureUsage_ShaderResource});
                       data.mask = builder.write(data.mask,
                                                 vrf::fg::ImageWrite {
                                                     .binding     = shaderVar(*cs, "t_Mask"),
                                                     .imageAspect = vrf::fg::ImageAspect::Color,
                                                 });
                   },
                   [this, extent, cs = *cs](const Data&, FrameGraphPassResources&, void* ctx) {
                       auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);

                       const auto& pipeline = getPipeline(PipelineDesc {});
                       if (!pipeline)
                           return;
                       rc.BindPipeline(pipeline);

                       const glm::ivec2 texSize {extent.width, extent.height};
                       rc.device.Core().CmdSetConstants(rc.cmd, 0, &texSize, sizeof(texSize));

                       const VriDispatchDesc dispatch = coverDispatch(cs, extent);
                       rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                   })
            .mask;
    }

} // namespace pvw
