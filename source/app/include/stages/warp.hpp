/*
 * Stage 2 of 3: synthesize the target view from the source view.
 *
 * Every strategy writes one RGBA buffer whose alpha encodes three states: valid, hole with a
 * background depth guide, and hole without one. The inpainting stage consumes only this buffer,
 * so the strategies are interchangeable.
 */
#pragma once

#include <glm/glm.hpp>

#include <fg/Blackboard.hpp>
#include <fg/Fwd.hpp>

#include "app_context.hpp"
#include "render_settings.hpp"
#include "stages/render_view.hpp"

namespace pvw
{
    struct WarpContext
    {
        FrameGraph&           fg;
        FrameGraphBlackboard& blackboard;
        const ReferenceView&  reference;
        const RenderSettings& settings;
        const CameraInfo&     referenceCamera;

        glm::mat4     targetView {1.0f};
        glm::mat4     targetProjection {1.0f};
        vrf::Extent2D extent {};
        WarpDebug*    debug {nullptr};
    };

    struct WarpResult
    {
        FrameGraphResource warped {-1};
        // Alpha convention of `warped`. Compute and graphics warping differ in the meaning of
        // alpha 0, and the pull-push decode depends on it.
        bool computeWarping {true};
    };

    class IWarp
    {
    public:
        virtual ~IWarp() = default;

        virtual void attach(AppContext&) = 0;
        virtual void detach()            = 0;

        [[nodiscard]] virtual WarpResult addPasses(const WarpContext&) = 0;
    };
} // namespace pvw
