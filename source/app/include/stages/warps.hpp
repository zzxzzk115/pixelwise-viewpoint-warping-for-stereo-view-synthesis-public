/*
 * The warp strategies; see warp.hpp for the interface.
 */
#pragma once

#include <memory>

#include "passes/blit_pass.hpp"
#include "passes/compute_warp_passes.hpp"
#include "passes/graphics_warp_pass.hpp"
#include "passes/iterative_depth_pass.hpp"
#include "stages/warp.hpp"

namespace pvw
{
    // Pixel-wise compute warping (Sec. IV): forward depth projection, optional scanline depth
    // filling, backward color reconstruction. With `iterative` the forward pass is replaced by
    // the iterative depth search (IterativeDepthPass) and the remaining passes are shared.
    class ComputeWarp final : public IWarp
    {
    public:
        explicit ComputeWarp(bool iterative = false) : m_Iterative {iterative} {}

        void                     attach(AppContext&) override;
        void                     detach() override;
        [[nodiscard]] WarpResult addPasses(const WarpContext&) override;

    private:
        bool                                     m_Iterative;
        std::unique_ptr<IterativeDepthPass>      m_IterativeDepth;
        std::unique_ptr<ComputeWarpForwardPass>  m_Forward;
        std::unique_ptr<DepthScanlineFillPass>   m_ScanlineFill;
        std::unique_ptr<ComputeWarpBackwardPass> m_Backward;
        std::unique_ptr<HoleMaskSnapshotPass>    m_HoleMask;
        std::unique_ptr<WriteCountSnapshotPass>  m_WriteCount;
        std::unique_ptr<BlitPass>                m_Snapshot;
    };

    // Graphics-based (mesh) warping baseline; see GraphicsWarpPass.
    class GraphicsWarp final : public IWarp
    {
    public:
        void                     attach(AppContext&) override;
        void                     detach() override;
        [[nodiscard]] WarpResult addPasses(const WarpContext&) override;

    private:
        std::unique_ptr<GraphicsWarpPass> m_Pass;
        // Produces the hole mask for the hole-masked metrics, as HoleMaskSnapshotPass does for
        // the compute warp.
        std::unique_ptr<GraphicsHoleMaskPass> m_HoleMask;
        // Selects the cells of the adaptive grid (--adaptive-grid).
        std::unique_ptr<AdaptiveGridPass> m_Adaptive;
    };
} // namespace pvw
