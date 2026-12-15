/*
 * Graphics-based (mesh) warping baseline: rasterizes a grid mesh that covers the source image and
 * is displaced by the forward warp. Primitives stretched beyond sideLenThreshold are pushed behind
 * the real geometry and marked as holes. The output uses the same alpha encoding as the compute
 * warp's.
 */
#pragma once

#include <vector>

#include <fg/Fwd.hpp>

#include "adaptive_grid_pass.hpp"
#include "pass_base.hpp"
#include "shader_cache.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    struct GraphicsWarpSettings
    {
        // Source pixels per grid cell; 1 matches the compute warp's per-pixel sampling.
        uint32_t gridSize {1};
        // Longest warped-NDC edge of a primitive before it is treated as a disocclusion.
        float    sideLenThreshold {0.01f};
        bool     depthAware {true};
        uint32_t skyAware {0}; // nonzero when the environment is rendered
        // Draw the quadtree cells of AdaptiveGridPass instead of the regular grid. adaptiveMaxCell
        // is the edge of the largest cell in source pixels, adaptiveTolerance the disparity
        // range, in target pixels, up to which a cell is kept whole.
        bool     adaptive {false};
        uint32_t adaptiveMaxCell {16};
        float    adaptiveTolerance {0.5f};
        bool     adaptiveCollinear {false}; // collinearity criterion instead of the depth range
    };

    struct GraphicsWarpData
    {
        FrameGraphResource warped {-1}; // warped color, pull-push alpha encoding
        FrameGraphResource depth {-1};
    };

    // Converts the warped target's alpha into the R8 disocclusion mask used by the hole-masked
    // metrics. Added only when a WarpDebug is requested.
    class GraphicsHoleMaskPass final : public PassBase<GraphicsHoleMaskPass>
    {
        friend class PassBase<GraphicsHoleMaskPass>;

    public:
        GraphicsHoleMaskPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        [[nodiscard]] FrameGraphResource addPass(FrameGraph&, FrameGraphResource warped, vrf::Extent2D);

        struct PipelineDesc
        {};
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc&) { return 0; }

    private:
        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };

    class GraphicsWarpPass final : public PassBase<GraphicsWarpPass>
    {
        friend class PassBase<GraphicsWarpPass>;

    public:
        GraphicsWarpPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders}
        {}
        ~GraphicsWarpPass();

        [[nodiscard]] GraphicsWarpData addPass(FrameGraph&,
                                               FrameGraphBlackboard&,
                                               FrameGraphResource color,
                                               FrameGraphResource depth,
                                               vrf::Extent2D      targetExtent,
                                               const GraphicsWarpSettings&,
                                               const AdaptiveGridData& adaptive = {});

    private:
        // The grid size is not part of the key: it rebuilds the mesh, not the pipeline.
        struct PipelineDesc
        {
            VriFormat colorFormat {VriFormat_Unknown};
            bool      depthAware {true};
            bool      adaptive {false};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, static_cast<uint32_t>(d.colorFormat));
            hashCombine(h, d.depthAware);
            hashCombine(h, d.adaptive);
            return h;
        }

        [[nodiscard]] static std::vector<vrf::ShaderKeyword> keywordsFor(const PipelineDesc&);
        [[nodiscard]] vrf::fg::PassPipeline                  createPipeline(const PipelineDesc&) const;
        void createOrUpdateImageMesh(vrf::Extent2D imageExtent, uint32_t gridSize);

        const ShaderCache& m_Shaders;

        VriBuffer* m_IndexBuffer {nullptr};
        uint32_t   m_IndexCount {0};
        uint32_t   m_ImageWidth {0};
        uint32_t   m_ImageHeight {0};
        uint32_t   m_GridSize {0};
        bool       m_MeshValid {false};

        // Replaced index buffers may still be referenced by frames in flight, so they are
        // destroyed after a frame countdown.
        struct RetiredBuffer
        {
            VriBuffer* buffer {nullptr};
            uint32_t   framesLeft {0};
        };
        std::vector<RetiredBuffer> m_RetiredIndexBuffers;

        // Adaptive grid: the cell count is copied to m_CellReadback once the grid has been drawn
        // for kCellCopyCall calls with the same extent and tolerance, and logged a few calls later.
        void reportAdaptiveCells(vrf::Extent2D source, uint32_t maxCell, float tolerance, bool collinear);

        VriBuffer* m_CellReadback {nullptr};
        uint32_t   m_CellCalls {0};
        uint32_t   m_CellWidth {0};
        uint32_t   m_CellHeight {0};
        float      m_CellTolerance {-1.0f};
        uint32_t   m_CellMax {0};
        bool       m_CellCollinear {false};
    };
} // namespace pvw
