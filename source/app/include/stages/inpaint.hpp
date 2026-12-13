/*
 * Stage 3 of 3: fill the disocclusion holes left by the warp.
 */
#pragma once

#include <memory>

#include <fg/FrameGraph.hpp>

#include "app_context.hpp"
#include "passes/pullpush_inpaint_pass.hpp"
#include "stages/render_view.hpp"

namespace pvw
{
    // Inputs of the inpainting stage.
    struct InpaintContext
    {
        FrameGraph&           fg;
        const RenderSettings& settings;

        FrameGraphResource warped {-1};
        // Alpha convention of `warped`. Compute and graphics warping differ in the meaning of
        // alpha 0, and the pull-push decode depends on it.
        bool computeWarping {true};

        WarpDebug* debug {nullptr};
    };

    // Depth-aware pull-push inpainting (Sec. V-D); see PullPushInpaintPass.
    class PullPushInpaint
    {
    public:
        void attach(AppContext&);
        void detach();

        // Returns the filled color. Post-processing is left to the caller.
        [[nodiscard]] FrameGraphResource addPasses(const InpaintContext&);

    private:
        std::unique_ptr<PullPushInpaintPass> m_Pass;
        std::unique_ptr<PullPushInpaintPass> m_SkyPass; // sky pass, run first when the sky is on
        // Last depth tolerance written to the log; each distinct value is logged once.
        float m_LoggedThreshold {-1.0f};
    };
} // namespace pvw
