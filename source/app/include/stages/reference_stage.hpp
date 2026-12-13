/*
 * Stage 1 of 3: render the source view directly.
 *
 * Shadow map -> G-buffer -> ambient occlusion -> deferred lighting -> post-processing. The
 * result is a ReferenceView, which the warp and the inpainting consume.
 *
 * A stage owns its passes, is attached and detached with the mode, and exposes one addPasses().
 */
#pragma once

#include <memory>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include "app_context.hpp"
#include "passes/deferred_lighting_pass.hpp"
#include "passes/gbuffer_pass.hpp"
#include "passes/post_passes.hpp"
#include "passes/shadow_pass.hpp"
#include "stages/render_view.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    class Scene;

    class ReferenceStage
    {
    public:
        void attach(AppContext& context);
        void detach();

        // LTC lookup tables and the environment map, imported into the graph by the owner.
        // `valid` means the tables are imported and area lights are enabled.
        struct Ltc
        {
            FrameGraphResource matrix {-1};
            FrameGraphResource magnitude {-1};
            bool               valid {false};
            FrameGraphResource envMap {-1};
            bool               hasEnvMap {false};
        };

        // `graphSerial` identifies the frame's graph, so the shadow map is imported once when
        // this stage is added a second time to the same graph.
        [[nodiscard]] ReferenceView addPasses(FrameGraph&,
                                              FrameGraphBlackboard&,
                                              Scene&,
                                              const CameraInfo&,
                                              vrf::Extent2D,
                                              const RenderSettings&,
                                              const Ltc&,
                                              uint64_t graphSerial);

        // The post-process pass is also applied to synthesized views, so it is shared from here.
        [[nodiscard]] PostProcessPass& postProcess() noexcept { return *m_PostProcessPass; }

    private:
        std::unique_ptr<GBufferPass>          m_GBufferPass;
        std::unique_ptr<ShadowPass>           m_ShadowPass;
        std::unique_ptr<DeferredLightingPass> m_LightingPass;
        std::unique_ptr<HbaoPass>             m_HbaoPass;
        std::unique_ptr<PostProcessPass>      m_PostProcessPass;
    };
} // namespace pvw
