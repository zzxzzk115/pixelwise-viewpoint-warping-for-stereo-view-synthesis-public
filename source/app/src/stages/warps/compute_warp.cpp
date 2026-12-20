// Compute-based warp, the method of the paper (Sec. IV): forward depth projection, scanline
// depth filling and backward colour reconstruction. Iterative depth warping can replace the
// forward pass as a baseline; the later passes are shared.

#include "stages/warps.hpp"

#include "upload_blocks.hpp"

namespace pvw
{
    namespace
    {
        // Maps the render settings to the backward pass. The three thresholds are the relative
        // depth tolerances of supplementary Eq. (1): same-surface t_s, outlier t_o and colour t_c.
        [[nodiscard]] BackwardWarpSettings makeBackwardSettings(const RenderSettings& settings)
        {
            BackwardWarpSettings out;
            out.depthSimilarityThreshold              = settings.disocclusion.sameSurfaceThreshold;
            out.depthDisparityThreshold4PostFix       = settings.disocclusion.silhouetteThreshold;
            out.depthDisparityThreshold4SamplingColor = settings.disocclusion.colorSampleThreshold;
            out.pointSampling                         = settings.disocclusion.pointSampling;
            out.depthAware                            = settings.inpaint.depthAware;
            out.scanlineFill                          = settings.disocclusion.depthFilling;
            out.postfixAaDepthFix                     = settings.disocclusion.repairSilhouetteDepth;
            out.useVisibilityBuffer                   = settings.disocclusion.visibilityBufferWarping;
            out.skyAware                              = settings.lighting.environment.enabled ? 1u : 0u;
            // The source visibility test and the column search follow the depth warp, so 2x2
            // splatting and iterative depth warping use them as well.
            out.occlusionAware = true;
            return out;
        }

        // Logs the tolerances and the sampling mode that the backward pass receives, once per
        // change.
        void logBackwardTolerances(const BackwardWarpSettings& s)
        {
            static float loggedSame  = -1.0f;
            static float loggedSil   = -1.0f;
            static float loggedCol   = -1.0f;
            static int   loggedPoint = -1;
            if (s.depthSimilarityThreshold == loggedSame && s.depthDisparityThreshold4PostFix == loggedSil &&
                s.depthDisparityThreshold4SamplingColor == loggedCol && int(s.pointSampling) == loggedPoint)
                return;
            loggedSame  = s.depthSimilarityThreshold;
            loggedSil   = s.depthDisparityThreshold4PostFix;
            loggedCol   = s.depthDisparityThreshold4SamplingColor;
            loggedPoint = int(s.pointSampling);
            vrf::LogInfo("pvw: warp tolerances same-surface {:.5f} silhouette {:.5f} color-sample {:.5f}",
                         loggedSame,
                         loggedSil,
                         loggedCol);
            vrf::LogInfo("pvw: backward colour sampling {}", s.pointSampling ? "point" : "depth-filtered bilinear");
        }

        // True for the debug views that show the warped image before inpainting. Inpainting updates
        // that image in place, so these views need a copy.
        [[nodiscard]] bool wantsRawBackward(const RenderSettings& settings)
        {
            return settings.debug.intermediateView == IntermediateView::WarpCorrectedDepth ||
                   settings.debug.intermediateView == IntermediateView::WarpBackward ||
                   settings.debug.intermediateView == IntermediateView::WarpBackwardHoles;
        }
    } // namespace

    void ComputeWarp::attach(AppContext& context)
    {
        m_IterativeDepth = std::make_unique<IterativeDepthPass>(context.device, context.shaders);
        m_Forward        = std::make_unique<ComputeWarpForwardPass>(context.device, context.shaders);
        m_ScanlineFill   = std::make_unique<DepthScanlineFillPass>(context.device, context.shaders);
        m_Backward       = std::make_unique<ComputeWarpBackwardPass>(context.device, context.shaders);
        m_HoleMask       = std::make_unique<HoleMaskSnapshotPass>(context.device, context.shaders);
        m_WriteCount     = std::make_unique<WriteCountSnapshotPass>(context.device, context.shaders);
        m_Snapshot       = std::make_unique<BlitPass>(context.device, context.shaders);
    }

    void ComputeWarp::detach()
    {
        m_IterativeDepth.reset();
        m_Forward.reset();
        m_ScanlineFill.reset();
        m_Backward.reset();
        m_HoleMask.reset();
        m_WriteCount.reset();
        m_Snapshot.reset();
    }

    WarpResult ComputeWarp::addPasses(const WarpContext& ctx)
    {
        // The warp block holds the forward and backward projections between the reference camera
        // and the target view.
        WarpInfo warpInfo;
        warpInfo.view           = ctx.targetView;
        warpInfo.viewProjection = ctx.targetProjection * ctx.targetView;
        uploadWarpBlock(ctx.fg, ctx.blackboard, warpInfo, ctx.referenceCamera);

        // The write counter is a shader variant of the forward pass, selected only for its view.
        const bool writeCount = ctx.debug && ctx.settings.debug.intermediateView == IntermediateView::WarpWriteCount;

        const auto forward = m_Iterative ? m_IterativeDepth->addPass(ctx.fg,
                                                                     ctx.blackboard,
                                                                     ctx.reference.depth,
                                                                     ctx.extent,
                                                                     ctx.settings.warp.iterativeSeeds,
                                                                     ctx.settings.warp.iterativeIterations) :
                                           m_Forward->addPass(ctx.fg,
                                                              ctx.blackboard,
                                                              ctx.reference.depth,
                                                              ctx.extent,
                                                              ctx.settings.warp.atomicVariant,
                                                              ctx.settings.warp.splatKernel,
                                                              writeCount);
        if (writeCount && forward.writeCount >= 0)
            ctx.debug->writeCount = m_WriteCount->addPass(ctx.fg, forward.writeCount, ctx.extent);
        if (ctx.debug && ctx.settings.disocclusion.depthFilling &&
            ctx.settings.debug.intermediateView == IntermediateView::WarpForwardDepth)
        {
            const auto unfilled         = m_HoleMask->addPass(ctx.fg, forward.holeDepthPayload, ctx.extent);
            ctx.debug->unfilledHoleMask = unfilled.mask;
            ctx.debug->unfilledDepth    = unfilled.depth;
        }
        const auto holeDepthPayload =
            ctx.settings.disocclusion.depthFilling ?
                m_ScanlineFill->addPass(ctx.fg, ctx.blackboard, forward.holeDepthPayload, ctx.extent) :
                forward.holeDepthPayload;
        if (ctx.debug)
        {
            // Hole mask and depth of the payload after depth filling, before colour reconstruction.
            const auto snapshot     = m_HoleMask->addPass(ctx.fg, holeDepthPayload, ctx.extent);
            ctx.debug->holeMask     = snapshot.mask;
            ctx.debug->forwardDepth = snapshot.depth;
        }

        auto settings = makeBackwardSettings(ctx.settings);
        logBackwardTolerances(settings);
        if (ctx.debug)
        {
            settings.holeMask      = ctx.debug->holeMask;
            settings.holeMaskValid = true;
        }
        const auto backward = m_Backward->addPass(ctx.fg,
                                                  ctx.blackboard,
                                                  ctx.reference.color,
                                                  ctx.reference.depth,
                                                  ctx.reference.sourceVisibility,
                                                  holeDepthPayload,
                                                  ctx.extent,
                                                  settings);
        if (ctx.debug)
        {
            ctx.debug->warped = wantsRawBackward(ctx.settings) ?
                                    m_Snapshot->addSnapshotPass(ctx.fg,
                                                                backward.backward,
                                                                ctx.settings.debug.intermediateView ==
                                                                    IntermediateView::WarpCorrectedDepth) :
                                    backward.backward;
            // With a skybox the backward pass updates the mask: sky-guided holes it resolves become
            // valid, pixels it cannot reconstruct become holes.
            if (settings.holeMaskValid && settings.skyAware != 0u)
                ctx.debug->holeMask = backward.holeMask;
        }
        return {.warped = backward.backward, .computeWarping = true};
    }

} // namespace pvw
