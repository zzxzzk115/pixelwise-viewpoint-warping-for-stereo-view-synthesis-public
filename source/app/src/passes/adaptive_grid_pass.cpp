// Adaptive grid of the mesh warping baseline. Three compute stages:
//
//   0  init    level 1 of the pyramid; also resets the draw arguments. Depth range: minimum
//              and maximum source depth over each 2x2-pixel cell. Collinearity: the node flags
//              and estimation error of each 2x2-pixel cell
//   1  reduce  one pass per further level, from the four children of each cell
//   2  select  per one-pixel cell, the level of the quadtree cell that contains it; the thread
//              at a cell's origin appends the cell to the draw list

#include "passes/adaptive_grid_pass.hpp"
#include "passes/pass_helpers.hpp"
#include "passes/pass_profiling.hpp"
#include "passes/shader_layout.hpp"
#include "upload_blocks.hpp"
#include <algorithm>
#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>
#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_buffer.hpp>
#include <vrf/fg/framegraph_texture.hpp>

namespace pvw
{
    namespace
    {
        constexpr uint32_t kMaxLevels = 4; // kAdaptiveGridMaxLevels in adaptive_grid_common.slang

        // AdaptiveGridConstants in the shader module.
        struct Constants
        {
            glm::ivec2 sourceSize, targetSize, inputSize, outputSize;
            uint32_t   inputOffset, outputOffset, levels;
            float      tolerance;
            uint32_t   levelOffset[kMaxLevels];
        };
        static_assert(sizeof(Constants) == 64);

        struct RangeData
        {
            FrameGraphResource range;
            FrameGraphResource cells;
        };
    } // namespace

    vrf::Expected<vrf::ResolvedShader> AdaptiveGridPass::resolveShader(const PipelineDesc& d) const
    {
        static constexpr const char* names[2][3] = {
            {"warp/adaptive_grid_init", "warp/adaptive_grid_reduce", "warp/adaptive_grid_select"},
            {"warp/adaptive_grid_collinear_init", "warp/adaptive_grid_collinear_reduce", "warp/adaptive_grid_select"}};
        if (d.stage == 2)
            return m_Shaders.resolve(
                names[0][2], vrf::ShaderStage::Compute, {{"COLLINEAR_GRID", d.collinear ? 1u : 0u}});
        return m_Shaders.resolve(names[d.collinear ? 1 : 0][d.stage], vrf::ShaderStage::Compute, {});
    }

    vrf::fg::PassPipeline AdaptiveGridPass::createPipeline(const PipelineDesc& d) const
    {
        auto cs = resolveShader(d);
        if (!cs)
        {
            vrf::LogError("AdaptiveGridPass: {}", cs.error().message);
            return {};
        }
        auto layout =
            buildLayoutFromReflection(m_Device, "AdaptiveGrid", {&*cs}, VriShaderStage_Compute, sizeof(Constants));
        return makeComputePipeline(m_Device, *cs, std::move(layout));
    }

    AdaptiveGridData AdaptiveGridPass::addPass(FrameGraph&              fg,
                                               FrameGraphBlackboard&    blackboard,
                                               const FrameGraphResource depth,
                                               const vrf::Extent2D      target,
                                               const uint32_t           maxCell,
                                               const float              tolerance,
                                               const bool               collinear)
    {
        const auto source = fg.getDescriptor<vrf::fg::FrameGraphTexture>(depth).extent;
        if (source.width < 3 || source.height < 3)
            return {};
        const glm::ivec2 cells {static_cast<int>(source.width) - 1, static_cast<int>(source.height) - 1};

        Constants pc {};
        pc.sourceSize = {source.width, source.height};
        pc.targetSize = {target.width, target.height};
        pc.tolerance  = tolerance;
        // Levels 1..levels, each holding the cells of that size that lie inside the image.
        uint32_t capacity = 0;
        for (uint32_t l = 1; l <= kMaxLevels && (1u << l) <= maxCell; ++l)
        {
            const glm::ivec2 size = cells >> static_cast<int>(l);
            if (size.x < 1 || size.y < 1)
                break;
            pc.levelOffset[l - 1] = capacity;
            capacity += static_cast<uint32_t>(size.x * size.y);
            pc.levels = l;
        }

        const auto warpBlock = blackboard.get<WarpUniformData>().warpMatrixBlock;
        const auto init      = resolveShader({0, collinear});
        const auto reduce    = resolveShader({1, collinear});
        const auto select    = resolveShader({2, collinear});
        if (!init || !reduce || !select)
        {
            vrf::LogError("AdaptiveGridPass: shader resolution failed");
            return {};
        }

        // Stage 0. Creates the pyramid and the cell buffer, which holds the draw arguments
        // and at most one cell per one-pixel cell: a storage buffer for the shaders that is also
        // usable as the argument buffer of the draw. The dispatch covers level 1.
        pc.outputSize   = cells >> 1;
        pc.outputOffset = pc.levelOffset[0];
        auto data       = addProfiledPass<RangeData>(
            fg,
            "AdaptiveGridInit",
            [&](FrameGraph::Builder& b, RangeData& d) {
                if (collinear)
                    b.read(warpBlock, shaderVar(*init, "u_Warp"));
                b.read(depth,
                       vrf::fg::TextureRead {.binding     = shaderVar(*init, "t_Depth"),
                                                   .type        = vrf::fg::TextureRead::Type::SampledImage,
                                                   .imageAspect = vrf::fg::ImageAspect::Depth});
                d.range = b.create<vrf::fg::FrameGraphBuffer>(
                    "AdaptiveGridPyramid",
                    {.type = vrf::fg::BufferType::StorageBuffer, .stride = sizeof(glm::vec2), .capacity = capacity});
                d.range = b.write(d.range, shaderVar(*init, "s_Pyramid"));
                d.cells = b.create<vrf::fg::FrameGraphBuffer>(
                    "AdaptiveGridCells",
                    {.type       = vrf::fg::BufferType::StorageBuffer,
                           .stride     = sizeof(uint32_t),
                           .capacity   = 4u + static_cast<uint32_t>(cells.x) * static_cast<uint32_t>(cells.y),
                           .extraUsage = VriBufferUsage_IndirectBuffer | VriBufferUsage_TransferSrc});
                d.cells = b.write(d.cells, shaderVar(*init, "s_Cells"));
            },
            [this, pc, collinear, cs = *init](const RangeData&, FrameGraphPassResources&, void* ctx) {
                auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                const auto& pipeline = getPipeline(PipelineDesc {0, collinear});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                const auto dispatch =
                    coverDispatch(cs, vrf::Extent2D {uint32_t(pc.outputSize.x), uint32_t(pc.outputSize.y)});
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });

        // Stage 1. Each pass reads one level of the pyramid and writes the next, so the buffer is
        // declared as a write. The dispatch covers the output level.
        for (uint32_t l = 2; l <= pc.levels; ++l)
        {
            pc.inputSize     = cells >> static_cast<int>(l - 1);
            pc.inputOffset   = pc.levelOffset[l - 2];
            pc.outputSize    = cells >> static_cast<int>(l);
            pc.outputOffset  = pc.levelOffset[l - 1];
            const auto input = data.range;
            data.range =
                addProfiledPass<RangeData>(
                    fg,
                    "AdaptiveGridReduce",
                    [&](FrameGraph::Builder& b, RangeData& d) {
                        d.range = b.write(input, shaderVar(*reduce, "s_Pyramid"));
                    },
                    [this, pc, collinear, cs = *reduce](const RangeData&, FrameGraphPassResources&, void* ctx) {
                        auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                        const auto& pipeline = getPipeline(PipelineDesc {1, collinear});
                        if (!pipeline)
                            return;
                        rc.BindPipeline(pipeline);
                        rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                        const auto dispatch =
                            coverDispatch(cs, vrf::Extent2D {uint32_t(pc.outputSize.x), uint32_t(pc.outputSize.y)});
                        rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
                    })
                    .range;
        }

        // Stage 2. Creates the level buffer. The dispatch covers the one-pixel cells.
        return addProfiledPass<AdaptiveGridData>(
            fg,
            "AdaptiveGridSelect",
            [&](FrameGraph::Builder& b, AdaptiveGridData& d) {
                if (!collinear)
                    b.read(warpBlock, shaderVar(*select, "u_Warp"));
                b.read(data.range, shaderVar(*select, "s_Pyramid"));
                d.levels = b.create<vrf::fg::FrameGraphBuffer>(
                    "AdaptiveGridLevels",
                    {.type     = vrf::fg::BufferType::StorageBuffer,
                     .stride   = sizeof(uint32_t),
                     .capacity = static_cast<uint32_t>(cells.x) * static_cast<uint32_t>(cells.y)});
                d.levels = b.write(d.levels, shaderVar(*select, "s_Level"));
                d.cells  = b.write(data.cells, shaderVar(*select, "s_Cells"));
            },
            [this, pc, cells, collinear, cs = *select](const AdaptiveGridData&, FrameGraphPassResources&, void* ctx) {
                auto&       rc       = *static_cast<vrf::fg::RenderContext*>(ctx);
                const auto& pipeline = getPipeline(PipelineDesc {2, collinear});
                if (!pipeline)
                    return;
                rc.BindPipeline(pipeline);
                rc.device.Core().CmdSetConstants(rc.cmd, 0, &pc, sizeof(pc));
                const auto dispatch = coverDispatch(cs, vrf::Extent2D {uint32_t(cells.x), uint32_t(cells.y)});
                rc.device.Core().CmdDispatch(rc.cmd, &dispatch);
            });
    }
} // namespace pvw
