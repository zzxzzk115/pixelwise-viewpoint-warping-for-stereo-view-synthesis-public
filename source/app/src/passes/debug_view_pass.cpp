// Debug visualizations of intermediate images, drawn as fullscreen raster passes: conversion of
// a linear colour image to sRGB, a depth image with holes marked, and a hole overlay on colour.

#include "passes/debug_view_pass.hpp"
#include "passes/pass_profiling.hpp"

#include <fg/FrameGraph.hpp>

#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/builders/graphics_pipeline_builder.hpp>

#include "passes/shader_layout.hpp"

namespace pvw
{
    namespace
    {
        constexpr VriFormat kDebugFormat = VriFormat_RGBA8_UNORM;

        // Push constants of debug/figure_depth: target size in pixels, the clip planes used to
        // linearize depth, whether holes are drawn in magenta, and whether depth is read from the
        // alpha channel of the warped image.
        struct FigureDepthPush
        {
            uint32_t width;
            uint32_t height;
            float    zNear;
            float    zFar;
            uint32_t markHoles;
            uint32_t alphaDepth;
        };

        struct OverlayPush
        {
            uint32_t width;
            uint32_t height;
        };
    } // namespace

    // Converts a linear colour image to sRGB in a new RGBA8 target.
    FrameGraphResource
    DebugViewPass::addPass(FrameGraph& fg, const FrameGraphResource source, const vrf::Extent2D extent)
    {
        const PipelineDesc desc {};
        const auto         fs = resolveFragment(desc);
        if (!fs)
        {
            vrf::LogError("DebugViewPass: {}", fs.error().message);
            return FrameGraphResource {-1};
        }

        return addProfiledPass<FrameGraphResource>(
            fg,
            "DebugViewPass",
            [&](FrameGraph::Builder& builder, FrameGraphResource& output) {
                builder.read(source,
                             vrf::fg::TextureRead {
                                 .binding     = shaderVar(*fs, "t_Source"),
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = vrf::fg::ImageAspect::Color,
                             });
                output = builder.create<vrf::fg::FrameGraphTexture>(
                    "DebugView",
                    {.extent = extent,
                     .format = kDebugFormat,
                     .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                output = builder.write(output,
                                       vrf::fg::Attachment {
                                           .index       = 0,
                                           .imageAspect = vrf::fg::ImageAspect::Color,
                                           .clearValue  = vrf::fg::ClearValue::OpaqueBlack,
                                       });
            },
            [this, desc, sampler = shaderVar(*fs, "s_Source").location](
                const FrameGraphResource&, FrameGraphPassResources&, void* ctx) {
                auto& rc = *static_cast<vrf::fg::RenderContext*>(ctx);
                rc.SetSampler(sampler.set, sampler.binding, rc.samplers["linearClamp"]);
                const auto& pipeline = getPipeline(desc);
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
    }

    // Greyscale view of a normalized depth image on a logarithmic scale between zNear and zFar,
    // near surfaces bright. Pixels set in the hole mask are drawn in magenta.
    FrameGraphResource DebugViewPass::addFigureDepthPass(FrameGraph&              fg,
                                                         const FrameGraphResource depth,
                                                         const FrameGraphResource holeMask,
                                                         const vrf::Extent2D      extent,
                                                         const float              zNear,
                                                         const float              zFar,
                                                         const bool               markHoles,
                                                         const bool               alphaDepth)
    {
        const PipelineDesc desc {.figureDepth = true};
        const auto         fs = resolveFragment(desc);
        if (!fs)
        {
            vrf::LogError("DebugViewPass: {}", fs.error().message);
            return FrameGraphResource {-1};
        }

        return addProfiledPass<FrameGraphResource>(
            fg,
            "FigureDepthPass",
            [&](FrameGraph::Builder& builder, FrameGraphResource& output) {
                const auto read = [&](const FrameGraphResource source, const char* name) {
                    builder.read(source,
                                 vrf::fg::TextureRead {
                                     .binding     = shaderVar(*fs, name),
                                     .type        = vrf::fg::TextureRead::Type::SampledImage,
                                     .imageAspect = vrf::fg::ImageAspect::Color,
                                 });
                };
                read(depth, "t_Depth");
                read(holeMask, "t_HoleMask");
                output = builder.create<vrf::fg::FrameGraphTexture>(
                    "FigureDepth",
                    {.extent = extent,
                     .format = kDebugFormat,
                     .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource});
                output = builder.write(output,
                                       vrf::fg::Attachment {
                                           .index       = 0,
                                           .imageAspect = vrf::fg::ImageAspect::Color,
                                           .clearValue  = vrf::fg::ClearValue::OpaqueBlack,
                                       });
            },
            [this, extent, zNear, zFar, markHoles, alphaDepth, desc](
                const FrameGraphResource&, FrameGraphPassResources&, void* ctx) {
                auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                const auto& pipeline = getPipeline(desc);
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                const FigureDepthPush push {
                    extent.width, extent.height, zNear, zFar, markHoles ? 1u : 0u, alphaDepth ? 1u : 0u};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &push, sizeof(push));
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
    }

    // Copies the colour image, with the format of the source, and draws the pixels set in the hole
    // mask in magenta. Alpha is passed through.
    FrameGraphResource DebugViewPass::addHoleOverlayPass(FrameGraph&              fg,
                                                         const FrameGraphResource color,
                                                         const FrameGraphResource holeMask,
                                                         const vrf::Extent2D      extent)
    {
        auto descriptor   = fg.getDescriptor<vrf::fg::FrameGraphTexture>(color);
        descriptor.extent = extent;
        descriptor.usage |= VriTextureUsage_ColorAttachment | VriTextureUsage_ShaderResource;

        const PipelineDesc desc {.holeOverlay = true, .overlayFormat = descriptor.format};
        const auto         fs = resolveFragment(desc);
        if (!fs)
        {
            vrf::LogError("DebugViewPass: {}", fs.error().message);
            return FrameGraphResource {-1};
        }

        return addProfiledPass<FrameGraphResource>(
            fg,
            "HoleOverlayPass",
            [&](FrameGraph::Builder& builder, FrameGraphResource& output) {
                const auto read = [&](const FrameGraphResource source, const char* name) {
                    builder.read(source,
                                 vrf::fg::TextureRead {
                                     .binding     = shaderVar(*fs, name),
                                     .type        = vrf::fg::TextureRead::Type::SampledImage,
                                     .imageAspect = vrf::fg::ImageAspect::Color,
                                 });
                };
                read(color, "t_Color");
                read(holeMask, "t_HoleMask");
                output = builder.create<vrf::fg::FrameGraphTexture>("HoleOverlay", descriptor);
                output = builder.write(output,
                                       vrf::fg::Attachment {
                                           .index       = 0,
                                           .imageAspect = vrf::fg::ImageAspect::Color,
                                           .clearValue  = vrf::fg::ClearValue::OpaqueBlack,
                                       });
            },
            [this, extent, desc](const FrameGraphResource&, FrameGraphPassResources&, void* ctx) {
                auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                const auto& pipeline = getPipeline(desc);
                if (!pipeline)
                    return;
                rc.BeginRendering();
                rc.BindPipeline(pipeline);
                const OverlayPush push {extent.width, extent.height};
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &push, sizeof(push));
                const VriDrawDesc draw {.vertexNum = 3, .instanceNum = 1};
                rc.device.Core().CmdDraw(rc.cmd, &draw);
                rc.EndRendering();
            });
    }

    const char* DebugViewPass::shaderIdFor(const PipelineDesc& desc)
    {
        if (desc.figureDepth)
            return "debug/figure_depth";
        if (desc.holeOverlay)
            return "debug/hole_overlay";
        return "debug/debug_view";
    }

    vrf::Expected<vrf::ResolvedShader> DebugViewPass::resolveFragment(const PipelineDesc& desc) const
    {
        return m_Shaders.resolve(shaderIdFor(desc), vrf::ShaderStage::Fragment);
    }

    vrf::fg::PassPipeline DebugViewPass::createPipeline(const PipelineDesc& desc) const
    {
        auto vs = m_Shaders.resolve(shaderIdFor(desc), vrf::ShaderStage::Vertex);
        auto fs = resolveFragment(desc);
        if (!vs || !fs)
        {
            vrf::LogError("DebugViewPass: shader resolve failed: {}", (!vs ? vs.error() : fs.error()).message);
            return {};
        }

        const uint32_t pushSize   = desc.figureDepth ? sizeof(FigureDepthPush) :
                                    desc.holeOverlay ? sizeof(OverlayPush) :
                                                       0u;
        auto           layoutInfo = buildLayoutFromReflection(
            m_Device, "DebugViewPass", {&*vs, &*fs}, VriShaderStage_Vertex | VriShaderStage_Fragment, pushSize);
        if (!layoutInfo)
            return {};

        auto pipeline = vrf::GraphicsPipelineBuilder {}
                            .SetPipelineLayout(layoutInfo->handle)
                            .AddShader(VriShaderStage_Vertex, vs->spirv, vs->spirvSize, vs->entryPoint.c_str())
                            .AddShader(VriShaderStage_Fragment, fs->spirv, fs->spirvSize, fs->entryPoint.c_str())
                            .SetTopology(VriPrimitiveTopology_TriangleList)
                            .SetCullMode(VriCullMode_None)
                            .AddColorAttachment(desc.holeOverlay ? desc.overlayFormat : kDebugFormat)
                            .Build(m_Device);
        if (!pipeline)
        {
            vrf::LogError("DebugViewPass: pipeline: {}", pipeline.error().message);
            return {};
        }
        return vrf::fg::PassPipeline {*pipeline, std::move(layoutInfo), false};
    }
} // namespace pvw
