// Iterative depth warping baseline with a single input layer and axis-aligned motion bounds,
// after Bowles et al., "Iterative Image Warping" (2012) and Lee et al., "Iterative Depth
// Warping" (2018).
//
// The pass replaces forward depth projection: it produces the same payload buffer, so scanline
// depth filling and the backward pass run unchanged. Three compute stages:
//
//   0  bounds init    per source pixel, the motion to its target position as a degenerate
//                     bounding box (min.xy, max.xy), in source-pixel units
//   1  bounds reduce  one pass per pyramid level, the union of the 2x2 boxes below
//   2  depth search   per target pixel, fixed-point searches started from seeds inside the
//                     motion bound; the nearest converged depth is written to the payload

#include "passes/iterative_depth_pass.hpp"
#include "passes/pass_helpers.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"
#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>
#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>

namespace pvw
{
    namespace
    {
        // Push constants shared by the three stages (IterativeConstants in the shader module). The
        // bounds pyramid is stored level after level in one buffer: input/outputOffset and
        // input/outputSize address the two levels of a reduce step, lastOffset the 1x1 level. seeds
        // and iterations are the search counts per target pixel; convergence is the accepted
        // fixed-point error in target pixels.
        struct Constants
        {
            glm::ivec2 sourceSize, targetSize, inputSize, outputSize;
            uint32_t   inputOffset, outputOffset, levels, lastOffset;
            uint32_t   seeds, iterations;
            float      convergence;
            uint32_t   pad;
        };
        static_assert(sizeof(Constants) == 64);
        struct BoundsData
        {
            FrameGraphResource bounds;
        };
    } // namespace

    vrf::Expected<vrf::ResolvedShader> IterativeDepthPass::resolveShader(const PipelineDesc& d) const
    {
        static constexpr const char* names[] = {
            "warp/iterative_bounds_init", "warp/iterative_bounds_reduce", "warp/iterative_depth_search"};
        return m_Shaders.resolve(names[d.stage], vrf::ShaderStage::Compute, {});
    }

    vrf::fg::PassPipeline IterativeDepthPass::createPipeline(const PipelineDesc& d) const
    {
        auto cs = resolveShader(d);
        if (!cs)
        {
            vrf::LogError("IterativeDepthPass: {}", cs.error().message);
            return {};
        }
        auto layout =
            buildLayoutFromReflection(m_Device, "IterativeDepth", {&*cs}, VriShaderStage_Compute, sizeof(Constants));
        return makeComputePipeline(m_Device, *cs, std::move(layout));
    }

    ForwardWarpData IterativeDepthPass::addPass(FrameGraph&              fg,
                                                FrameGraphBlackboard&    blackboard,
                                                const FrameGraphResource depth,
                                                const vrf::Extent2D      target,
                                                const uint32_t           seeds,
                                                const uint32_t           iterations)
    {
        const auto source = fg.getDescriptor<vrf::fg::FrameGraphTexture>(depth).extent;
        Constants  pc {};
        pc.sourceSize = {source.width, source.height};
        pc.targetSize = {target.width, target.height};
        pc.inputSize = pc.outputSize = pc.sourceSize;
        pc.seeds                     = seeds;
        pc.iterations                = iterations;
        pc.convergence               = 0.5f;
        // Pyramid of the source extent, halving with rounding up until 1x1.
        uint32_t capacity = 0;
        auto     size     = pc.sourceSize;
        for (;;)
        {
            pc.lastOffset = capacity;
            capacity += size.x * size.y;
            ++pc.levels;
            if (size == glm::ivec2(1))
                break;
            size = (size + 1) / 2;
        }
        const auto warpBlock = blackboard.get<WarpUniformData>().warpMatrixBlock;
        const auto init      = resolveShader({0});
        const auto reduce    = resolveShader({1});
        const auto search    = resolveShader({2});
        if (!init || !reduce || !search)
        {
            vrf::LogError("IterativeDepthPass: shader resolution failed");
            return {};
        }
        // Stage 0. Creates the bounds buffer (one vec4 per pyramid entry) and fills level 0. The
        // dispatch covers the source extent.
        auto bounds = addProfiledPass<BoundsData>(
                          fg,
                          "IterativeBoundsInit",
                          [&](FrameGraph::Builder& b, BoundsData& d) {
                              b.read(warpBlock, shaderVar(*init, "u_Warp"));
                              b.read(depth,
                                     vrf::fg::TextureRead {.binding     = shaderVar(*init, "t_Depth"),
                                                           .type        = vrf::fg::TextureRead::Type::SampledImage,
                                                           .imageAspect = vrf::fg::ImageAspect::Depth});
                              d.bounds =
                                  b.create<vrf::fg::FrameGraphBuffer>("IterativeMotionBounds",
                                                                      {.type     = vrf::fg::BufferType::StorageBuffer,
                                                                       .stride   = sizeof(glm::vec4),
                                                                       .capacity = capacity});
                              d.bounds = b.write(d.bounds, shaderVar(*init, "s_Bounds"));
                          },
                          [this, pc, source, cs = *init](const BoundsData&, FrameGraphPassResources&, void* ctx) {
                              auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                              const auto& pipeline = getPipeline(PipelineDesc {0});
                              if (!pipeline)
                                  return;
                              rc.BindPipeline(pipeline);
                              rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                              const auto dispatch = coverDispatch(cs, source);
                              rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                          })
                          .bounds;
        // Stage 1. Each pass reads one level of the bounds buffer and writes the next, so the
        // buffer is declared as a write. The dispatch covers the output level.
        for (uint32_t l = 1; l < pc.levels; ++l)
        {
            pc.outputOffset  = pc.inputOffset + pc.inputSize.x * pc.inputSize.y;
            pc.outputSize    = (pc.inputSize + 1) / 2;
            const auto input = bounds;
            bounds           = addProfiledPass<BoundsData>(
                         fg,
                         "IterativeBoundsReduce",
                         [&](FrameGraph::Builder& b, BoundsData& d) {
                             d.bounds = b.write(input, shaderVar(*reduce, "s_Bounds"));
                         },
                         [this, pc, cs = *reduce](const BoundsData&, FrameGraphPassResources&, void* ctx) {
                             auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                             const auto& pipeline = getPipeline(PipelineDesc {1});
                             if (!pipeline)
                                 return;
                             rc.BindPipeline(pipeline);
                             rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                             const auto dispatch = coverDispatch(
                                 cs, vrf::Extent2D {uint32_t(pc.outputSize.x), uint32_t(pc.outputSize.y)});
                             rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                         })
                         .bounds;
            pc.inputSize   = pc.outputSize;
            pc.inputOffset = pc.outputOffset;
        }
        // Stage 2. Creates the payload buffer for the target extent. The shader writes every entry,
        // a hole where no search converges, so the buffer needs no clear. The dispatch covers the
        // target extent.
        return addProfiledPass<ForwardWarpData>(
            fg,
            "IterativeDepthSearch",
            [&](FrameGraph::Builder& b, ForwardWarpData& d) {
                b.read(warpBlock, shaderVar(*search, "u_Warp"));
                b.read(depth,
                       vrf::fg::TextureRead {.binding     = shaderVar(*search, "t_Depth"),
                                             .type        = vrf::fg::TextureRead::Type::SampledImage,
                                             .imageAspect = vrf::fg::ImageAspect::Depth});
                b.read(bounds, shaderVar(*search, "s_Bounds"));
                d.holeDepthPayload = b.create<vrf::fg::FrameGraphBuffer>("IterativeDepthPayload",
                                                                         {.type   = vrf::fg::BufferType::StorageBuffer,
                                                                          .stride = sizeof(uint32_t),
                                                                          .capacity = target.width * target.height});
                d.holeDepthPayload = b.write(d.holeDepthPayload, shaderVar(*search, "s_Payload"));
            },
            [this, pc, target, cs = *search](const ForwardWarpData&, FrameGraphPassResources&, void* ctx) {
                auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                const auto& pipeline = getPipeline(PipelineDesc {2});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                const auto dispatch = coverDispatch(cs, target);
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });
    }
} // namespace pvw
