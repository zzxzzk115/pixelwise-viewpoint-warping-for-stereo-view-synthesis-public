/*
 * The pipeline every mode renders through:
 *
 *     source view     ->  warp to the target view  ->  fill the disocclusion holes
 *     ReferenceStage      IWarp (stages/warp.hpp)      PullPushInpaint (stages/inpaint.hpp)
 *                         - ComputeWarp (pixel-wise and iterative)
 *                         - GraphicsWarp
 *
 * One warp strategy is constructed per WarpMethod value and selected by index.
 */
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/fg/texture.hpp>

#include "app_context.hpp"
#include "passes/blit_pass.hpp"
#include "passes/debug_view_pass.hpp"
#include "scene.hpp"
#include "stages/inpaint.hpp"
#include "stages/reference_stage.hpp"
#include "stages/render_view.hpp"
#include "stages/warp.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    // Parts of the scene to load. A --scene path replaces the models of the profile; the
    // bistro profile keeps its placement transform.
    [[nodiscard]] std::vector<ScenePart> SceneParts(const std::string& sceneOverride, const std::string& sceneProfile);

    // Identifies the scene that SceneParts returns for the same arguments (SharedAssets::key).
    [[nodiscard]] std::string SceneAssetKey(const std::string& sceneOverride, const std::string& sceneProfile);

    class StereoPipeline
    {
    public:
        using View      = ReferenceView;
        using WarpDebug = pvw::WarpDebug;

        // Creates the stages and obtains the scene; an empty sceneOverride selects the scene
        // profile's built-in scene. Returns false if the scene failed to load.
        //
        // The scene and LTC lookup tables are taken from context.sharedAssets, so a mode switch
        // does not reload them. The application normally loads the scene there before it
        // attaches a mode; when it is absent it is loaded here, which blocks.
        [[nodiscard]] bool attach(AppContext& context, const std::string& sceneOverride);
        void               detach(AppContext& context);

        [[nodiscard]] bool         hasScene() const noexcept { return m_Scene != nullptr; }
        [[nodiscard]] const Scene& scene() const noexcept { return *m_Scene; }

        // Renders the source view from the given camera; returns its color, depth and G-buffer
        // channels.
        [[nodiscard]] View renderReference(FrameGraph&,
                                           FrameGraphBlackboard&,
                                           const CameraInfo&,
                                           vrf::Extent2D,
                                           const RenderSettings&,
                                           uint64_t graphSerial);

        // Synthesizes the target view from a rendered source view: warp, inpaint, post-process.
        // The target projection is a separate argument because each eye has its own, possibly
        // asymmetric, frustum. `referenceCamera` is the camera of the source view.
        [[nodiscard]] FrameGraphResource warpInpaint(FrameGraph&           fg,
                                                     FrameGraphBlackboard& blackboard,
                                                     const View&           reference,
                                                     const glm::mat4&      targetView,
                                                     const glm::mat4&      targetProjection,
                                                     const CameraInfo&     referenceCamera,
                                                     vrf::Extent2D         extent,
                                                     const RenderSettings& settings,
                                                     WarpDebug*            debug = nullptr);

        struct EyePair
        {
            FrameGraphResource left {-1};
            FrameGraphResource right {-1};
        };

        // Time-warping (Sec. V-C): a rendered frame is stored and the next frame is synthesized
        // from it at the new head pose. A framegraph transient does not outlive its graph, so
        // one persistent slot per eye holds the previous rendered color and depth and the
        // camera they were rendered from.
        void               storeTimeWarpHistory(FrameGraph&, const View& reference, const CameraInfo&, uint32_t eye);
        [[nodiscard]] bool hasTimeWarpHistory(uint32_t eye) const;
        [[nodiscard]] const CameraInfo& timeWarpCamera(uint32_t eye) const;
        [[nodiscard]] View importTimeWarpSource(FrameGraph&, FrameGraphBlackboard&, uint32_t eye, vrf::Extent2D);
        void               discardTimeWarpHistory();

        // Center warping: synthesizes both eyes from one source view, each with its own warp.
        // `debug` receives the intermediates of the right eye, or of the left with
        // RenderSettings::debug.centerLeftEye.
        [[nodiscard]] EyePair warpInpaintEyes(FrameGraph&           fg,
                                              FrameGraphBlackboard& blackboard,
                                              const View&           reference,
                                              const glm::mat4&      leftView,
                                              const glm::mat4&      leftProjection,
                                              const glm::mat4&      rightView,
                                              const glm::mat4&      rightProjection,
                                              const CameraInfo&     referenceCamera,
                                              vrf::Extent2D         extent,
                                              const RenderSettings& settings,
                                              WarpDebug*            debug = nullptr);

        // Passes the modes use directly.
        [[nodiscard]] BlitPass&      blitPass() noexcept { return *m_BlitPass; }
        [[nodiscard]] DebugViewPass& debugViewPass() noexcept { return *m_DebugViewPass; }

    private:
        // Inpainting followed by the post-process pass.
        [[nodiscard]] FrameGraphResource inpaintAndPresent(FrameGraph&,
                                                           FrameGraphResource warped,
                                                           bool               computeWarping,
                                                           const View&        reference,
                                                           vrf::Extent2D,
                                                           const RenderSettings&,
                                                           WarpDebug* debug);

        // Imports the LTC lookup tables for this frame; the result is invalid when there are none.
        [[nodiscard]] ReferenceStage::Ltc importLtc(FrameGraph&, const RenderSettings&);

        // Copies a framegraph texture into `dst`, (re)creating `dst` when the source's extent or
        // format changes. `aspect` selects color or depth.
        void
        mirrorToPersistent(FrameGraph&, FrameGraphResource src, vrf::fg::Texture& dst, vrf::fg::ImageAspect aspect);

        // The previous rendered frame, per eye. See storeTimeWarpHistory().
        struct TimeWarpSlot
        {
            vrf::fg::Texture color;
            vrf::fg::Texture depth;
            CameraInfo       camera {};
            bool             valid {false};
        };
        TimeWarpSlot m_TimeWarp[2];
        // 1x1 R32_UINT texture bound as the source visibility buffer when warping from a stored
        // frame, which has none. It is not sampled.
        vrf::fg::Texture m_TimeWarpVisibilityStub;

        vrf::RenderDevice* m_Device {nullptr}; // set in attach()

        // One strategy per WarpMethod value.
        [[nodiscard]] IWarp& warpFor(const WarpMethod method) const { return *m_Warps[static_cast<size_t>(method)]; }
        [[nodiscard]] IWarp& selectWarp(const RenderSettings&) const;

        ReferenceStage                                       m_Reference;
        std::array<std::unique_ptr<IWarp>, kWarpMethodCount> m_Warps;
        PullPushInpaint                                      m_Inpaint;

        std::unique_ptr<BlitPass>      m_BlitPass;
        std::unique_ptr<DebugViewPass> m_DebugViewPass;

        // Shared with the application's SharedAssets.
        std::shared_ptr<Scene> m_Scene;

        std::shared_ptr<LtcLut> m_LtcMatrix;
        std::shared_ptr<LtcLut> m_LtcMagnitude;
        bool                    m_HasLtc {false};
        std::shared_ptr<LtcLut> m_EnvMap;
        bool                    m_HasEnvMap {false};
    };
} // namespace pvw
