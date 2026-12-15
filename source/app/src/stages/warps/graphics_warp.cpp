// Graphics-based (mesh) warping: one raster pass over the grid mesh, and the hole mask for
// debug views and metrics.

#include "stages/warps.hpp"

#include <algorithm>
#include <bit>

#include <vrf/core/log.hpp>

#include "upload_blocks.hpp"

namespace pvw
{
    namespace
    {
        [[nodiscard]] GraphicsWarpSettings makeSettings(const RenderSettings& settings, const vrf::Extent2D extent)
        {
            GraphicsWarpSettings out;
            out.gridSize         = std::max(settings.warp.gridSize, 1u);
            out.sideLenThreshold = settings.warp.autoSideLen ?
                                       autoSideLenThreshold(out.gridSize, extent.width, extent.height) :
                                       settings.warp.sideLenThreshold;
            out.depthAware       = settings.inpaint.depthAware;
            out.skyAware         = settings.lighting.environment.enabled ? 1u : 0u;
            // With the adaptive grid the grid size is the largest cell, a power of two. At 1 no cell
            // can be kept whole, which is the regular grid.
            out.adaptiveMaxCell   = std::bit_floor(std::min(out.gridSize, 16u));
            out.adaptive          = settings.warp.adaptiveGrid && out.adaptiveMaxCell >= 2;
            out.adaptiveTolerance = settings.warp.adaptiveGridTolerance;
            out.adaptiveCollinear = settings.warp.adaptiveGridCollinear;
            if (out.adaptive)
            {
                // The adaptive grid has one-pixel cells where it is divided fully, so the
                // edge-length threshold is that of grid size 1.
                out.gridSize = 1;
                if (settings.warp.autoSideLen)
                    out.sideLenThreshold = autoSideLenThreshold(1, extent.width, extent.height);
            }
            return out;
        }

        // Logs the edge-length threshold in use, once per change. The automatic threshold depends
        // on the grid size and the target extent.
        void reportThreshold(const GraphicsWarpSettings& s, const vrf::Extent2D extent, bool automatic)
        {
            static float    lastValue {-1.0f};
            static uint32_t lastWidth {0}, lastHeight {0}, lastGrid {0};
            if (s.sideLenThreshold == lastValue && extent.width == lastWidth && extent.height == lastHeight &&
                s.gridSize == lastGrid)
                return;
            lastValue  = s.sideLenThreshold;
            lastWidth  = extent.width;
            lastHeight = extent.height;
            lastGrid   = s.gridSize;
            vrf::LogInfo("GraphicsWarp: sideLenThreshold {:.5f} ({}), gridSize {} at {}x{} - cell rest "
                         "diagonal {:.5f}, ratio {:.2f}x",
                         s.sideLenThreshold,
                         automatic ? "auto" : "manual",
                         s.gridSize,
                         extent.width,
                         extent.height,
                         gridCellRestDiagonal(s.gridSize, extent.width, extent.height),
                         s.sideLenThreshold /
                             std::max(gridCellRestDiagonal(s.gridSize, extent.width, extent.height), 1e-9f));
        }
    } // namespace

    void GraphicsWarp::attach(AppContext& context)
    {
        m_Pass     = std::make_unique<GraphicsWarpPass>(context.device, context.shaders);
        m_HoleMask = std::make_unique<GraphicsHoleMaskPass>(context.device, context.shaders);
        m_Adaptive = std::make_unique<AdaptiveGridPass>(context.device, context.shaders);
    }

    void GraphicsWarp::detach()
    {
        m_Pass.reset();
        m_HoleMask.reset();
        m_Adaptive.reset();
    }

    WarpResult GraphicsWarp::addPasses(const WarpContext& ctx)
    {
        WarpInfo warpInfo;
        warpInfo.view           = ctx.targetView;
        warpInfo.viewProjection = ctx.targetProjection * ctx.targetView;
        uploadWarpBlock(ctx.fg, ctx.blackboard, warpInfo, ctx.referenceCamera);

        const auto settings = makeSettings(ctx.settings, ctx.extent);
        reportThreshold(settings, ctx.extent, ctx.settings.warp.autoSideLen);
        AdaptiveGridData adaptive;
        if (settings.adaptive)
            adaptive = m_Adaptive->addPass(ctx.fg,
                                           ctx.blackboard,
                                           ctx.reference.depth,
                                           ctx.extent,
                                           settings.adaptiveMaxCell,
                                           settings.adaptiveTolerance,
                                           settings.adaptiveCollinear);
        const auto result = m_Pass->addPass(
            ctx.fg, ctx.blackboard, ctx.reference.color, ctx.reference.depth, ctx.extent, settings, adaptive);
        if (ctx.debug)
        {
            ctx.debug->warped   = result.warped;
            ctx.debug->holeMask = m_HoleMask->addPass(ctx.fg, result.warped, ctx.extent);
        }
        return {.warped = result.warped, .computeWarping = false};
    }
} // namespace pvw
