/*
 * VR mode. One eye is rendered and the other is synthesized from it by pixel-wise warping and
 * pull-push inpainting (lateral warping, Sec. V-A), or both eyes are synthesized from a center
 * view (center warping, Sec. V-B). With warp mode None both eyes are rendered directly. Runs on
 * an OpenXR session or on the desktop stereo simulator (--sim); the Viewport panel shows the
 * eye views side by side.
 */
#include <algorithm>
#include <cmath>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>
#include <glm/gtc/matrix_transform.hpp>
#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif

#include "gui/panel_target.hpp"
#include "mode.hpp"
#include "mode_registry.hpp"
#include "scene_spawn.hpp"
#include "stereo_pipeline.hpp"

namespace pvw
{
    namespace
    {
        // Places the viewer at the scene's spawn pose instead of the rig origin. The rig reports
        // poses in its own space (LOCAL for OpenXR, head at the origin for the simulator). `view`
        // maps world to eye, so the inverse of the world-from-rig transform is composed on the
        // right.
        void ApplyStage(vrf::xr::StereoFrame& frame, const glm::mat4& stage)
        {
            const glm::mat4 inv    = glm::inverse(stage);
            const glm::quat stageQ = glm::quat_cast(glm::mat3 {stage});
            for (auto& eye : frame.views.eye)
            {
                eye.pose.position    = glm::vec3 {stage * glm::vec4 {eye.pose.position, 1.0f}};
                eye.pose.orientation = stageQ * eye.pose.orientation;
                eye.view             = eye.view * inv;
            }
        }

        CameraInfo cameraFromEye(const vrf::xr::EyeView& eye, const float nearZ, const float farZ)
        {
            CameraInfo camera;
            camera.view       = eye.view;
            camera.projection = eye.proj;
            camera.zNear      = nearZ;
            camera.zFar       = farZ;
            // Vertical FOV from the (possibly asymmetric) projection: proj[1][1] is 2n/(t-b).
            camera.fovY = glm::degrees(2.0f * std::atan(1.0f / eye.proj[1][1]));
            return camera;
        }

        bool isSrgbFormat(const VriFormat format)
        {
            return format == VriFormat_RGBA8_SRGB || format == VriFormat_BGRA8_SRGB;
        }

        // Camera and render extent of the center view (Sec. V-B). The center FOV is the
        // tangent-space union of both eye FOVs, scaled per axis, with an off-axis projection
        // built from it. The camera is pulled back along its forward axis so that its frustum
        // encloses both eyes, and the extent follows from the aspect ratio of the projection.
        struct CenterSetup
        {
            CameraInfo    camera;
            vrf::Extent2D extent;
        };

        CenterSetup buildCenterSetup(const vrf::xr::StereoFrame& frame,
                                     const vrf::Extent2D         eyeExtent,
                                     const float                 centerFovXScale,
                                     const float                 centerFovYScale,
                                     const float                 centerZOffsetFactor)
        {
            using vrf::xr::Fov;
            const Fov&  fovLeft  = frame.views.eye[0].fov;
            const Fov&  fovRight = frame.views.eye[1].fov;
            const float kNear    = frame.views.nearZ;
            const float kFar     = frame.views.farZ;
            const float fx       = centerFovXScale > 0.0f ? centerFovXScale : 1.0f;
            const float fy       = centerFovYScale > 0.0f ? centerFovYScale : 1.0f;

            // 1) Center FOV: tangent-space union of both eyes (left/down negative, right/up
            //    positive).
            const float tanUnionLeft  = std::min(std::tan(fovLeft.angleLeft), std::tan(fovRight.angleLeft));
            const float tanUnionRight = std::max(std::tan(fovLeft.angleRight), std::tan(fovRight.angleRight));
            const float tanUnionUp    = std::max(std::tan(fovLeft.angleUp), std::tan(fovRight.angleUp));
            const float tanUnionDown =
                std::max(std::tan(std::abs(fovLeft.angleDown)), std::tan(std::abs(fovRight.angleDown)));
            Fov fovCenter;
            fovCenter.angleLeft  = std::atan(tanUnionLeft * fx);
            fovCenter.angleRight = std::atan(tanUnionRight * fx);
            fovCenter.angleUp    = std::atan(tanUnionUp * fy);
            fovCenter.angleDown  = -std::atan(tanUnionDown * fy);

            // 2) Pull the center camera back along its forward axis so that its frustum encloses
            //    both eyes.
            const float     ipd     = glm::length(frame.views.eye[1].pose.position - frame.views.eye[0].pose.position);
            const float     zOffset = ipd * 0.5f * std::tan(std::abs(fovLeft.angleLeft));
            const glm::vec3 midPos  = (frame.views.eye[0].pose.position + frame.views.eye[1].pose.position) * 0.5f;
            const glm::quat rot     = frame.views.eye[0].pose.orientation;
            const glm::vec3 forward = rot * glm::vec3 {0.0f, 0.0f, -1.0f};
            const glm::vec3 up      = rot * glm::vec3 {0.0f, 1.0f, 0.0f};
            const glm::vec3 eyePos  = midPos - forward * (zOffset * centerZOffsetFactor); // local +Z = backward

            // 3) Near and far planes of the pulled-back center camera.
            const float leftAspect = static_cast<float>(eyeExtent.width) / static_cast<float>(eyeExtent.height);
            const float centerTanWidth =
                std::abs(std::tan(fovCenter.angleLeft)) + std::abs(std::tan(fovCenter.angleRight));
            const float centerTanHeight =
                std::abs(std::tan(fovCenter.angleUp)) + std::abs(std::tan(fovCenter.angleDown));
            const float centerAspect     = centerTanWidth / centerTanHeight;
            const float zNearForSameSize = kNear * (centerAspect / leftAspect);
            const float zOffsetCenter    = (kNear + zOffset) - zNearForSameSize;
            const float zNear            = kNear + zOffsetCenter * centerZOffsetFactor;
            const float zFar             = kFar - kNear + zNear;

            // 4) Off-axis center projection, and the extent from its aspect ratio.
            const glm::mat4 centerProj    = vrf::xr::ProjectionFromFov(fovCenter, zNear, zFar);
            const float     currentHeight = zNear / kNear * static_cast<float>(eyeExtent.height);
            const float     projAspect    = std::abs(centerProj[1][1]) / centerProj[0][0];

            CenterSetup out;
            out.camera.view       = glm::lookAt(eyePos, eyePos + forward, up);
            out.camera.projection = centerProj;
            out.camera.zNear      = zNear;
            out.camera.zFar       = zFar;
            out.camera.fovY       = glm::degrees(2.0f * std::atan(1.0f / centerProj[1][1]));
            out.extent = {static_cast<uint32_t>(currentHeight * projAspect), static_cast<uint32_t>(currentHeight)};
            return out;
        }

        // Wider reference (Sec. V-A, Eq. 6): widens the reference eye's frustum on the side
        // facing the target eye, so the warp has source data past the target's edge instead of a
        // disocclusion band along the image border. At scale 1 the widened frustum covers the
        // target's at every depth; the near plane is the limiting case, hence the ipd / zNear
        // term. The width grows by the tangent ratio so that the angular density matches the eye
        // target. displayCrop selects the original FOV for presentation on the headset.
        struct WiderSetup
        {
            CameraInfo    camera;
            vrf::Extent2D extent;
            glm::vec4     displayCrop {0.0f, 0.0f, 1.0f, 1.0f}; // the original FOV in the wide image
        };

        WiderSetup buildWiderReference(const vrf::xr::StereoFrame& frame,
                                       const vrf::Extent2D         eyeExtent,
                                       const float                 scale,
                                       const uint32_t              referenceEye) // 0 widens right, 1 left
        {
            using vrf::xr::Fov;
            const Fov&  fov   = frame.views.eye[referenceEye].fov;
            const float zNear = frame.views.nearZ;
            const float ipd   = glm::length(frame.views.eye[1].pose.position - frame.views.eye[0].pose.position);

            const float tanL = std::tan(std::abs(fov.angleLeft));
            const float tanR = std::tan(fov.angleRight);

            Fov   wide     = fov;
            float tanWidth = tanL + tanR;
            float tanWideWidth;
            if (referenceEye == 0)
            {
                // The left eye is the reference; the target is to its right.
                const float tanWide = tanR + (tanL + ipd / zNear - tanR) * scale;
                wide.angleRight     = std::atan(tanWide);
                tanWideWidth        = tanL + tanWide;
            }
            else
            {
                // The right eye is the reference; the target is to its left.
                const float tanWide = tanL + (tanR + ipd / zNear - tanL) * scale;
                wide.angleLeft      = -std::atan(tanWide);
                tanWideWidth        = tanWide + tanR;
            }

            WiderSetup out;
            out.camera             = cameraFromEye(frame.views.eye[referenceEye], zNear, frame.views.farZ);
            out.camera.projection  = vrf::xr::ProjectionFromFov(wide, zNear, frame.views.farZ);
            out.camera.fovY        = glm::degrees(2.0f * std::atan(1.0f / out.camera.projection[1][1]));
            const float widthScale = tanWideWidth / std::max(tanWidth, 1e-5f);
            out.extent = {static_cast<uint32_t>(std::lround(static_cast<float>(eyeExtent.width) * widthScale)),
                          eyeExtent.height};
            // The original FOV sits at the un-widened side of the wide image.
            const float cropW = tanWidth / std::max(tanWideWidth, 1e-5f);
            out.displayCrop   = {referenceEye == 0 ? 0.0f : 1.0f - cropW, 0.0f, cropW, 1.0f};
            return out;
        }
    } // namespace

    class VrMode final : public IMode
    {
    public:
        void onAttach(AppContext& context) override
        {
            (void)m_Core.attach(context, context.sceneOverride); // a failed load is reported as fatal
            if (m_Core.hasScene())
            {
                m_Stage = SpawnFor(context.sceneOverride,
                                   context.sceneProfile,
                                   m_Core.scene().boundsMin(),
                                   m_Core.scene().boundsMax())
                              .stageTransform();
            }
        }
        void onDetach(AppContext& context) override
        {
            // The panel targets are released below; clear the flags that say they hold an image.
            m_PreviewValid = false;
            m_CenterValid  = false;
            m_GraphValid   = false;
            m_LeftView.reset(context);
            m_RightView.reset(context);
            m_CenterView.reset(context);
            m_Core.detach(context);
        }

        void onUpdate(AppContext& context) override
        {
            // m_GraphValid: this frame's graph produced m_PreviewLeft/Right. Those are
            //   FrameGraphResource ids, valid only in the graph that created them, so the flag is
            //   cleared every frame; onRenderStereo is not called while the XR session is stopped.
            // m_PreviewValid: the PanelTargets hold a rendered image. The textures are persistent
            //   and the ImGui pass runs before onRenderStereo, so the panel shows the previous
            //   frame's target and the flag persists across frames.
            m_GraphValid = false;
            m_LeftView.processSave(context);
            m_RightView.processSave(context);
            m_CenterView.processSave(context);
        }

        [[nodiscard]] bool wantsStereo() const override { return true; }

        void onRenderStereo(AppContext&                 context,
                            FrameGraph&                 fg,
                            const FrameGraphResource    eyeTarget,
                            const vrf::xr::StereoFrame& rigFrame) override
        {
            if (!m_Core.hasScene() || context.shaders.empty() || !context.rig)
                return;

            vrf::xr::StereoFrame frame = rigFrame;
            ApplyStage(frame, m_Stage);

            const auto      extent      = frame.extent;
            const VriFormat eyeFormat   = context.rig->ColorFormat();
            const bool      encodeGamma = !isSrgbFormat(eyeFormat); // sRGB targets encode in hardware

            const CameraInfo      leftCamera  = cameraFromEye(frame.views.eye[0], frame.views.nearZ, frame.views.farZ);
            const CameraInfo      rightCamera = cameraFromEye(frame.views.eye[1], frame.views.nearZ, frame.views.farZ);
            const RenderSettings& rs          = context.renderSettings;
            const WarpMode        mode        = rs.warp.mode;

            FrameGraphBlackboard blackboard;
            FrameGraphResource   leftColor {}, rightColor {};
            m_CenterValid = false;

            if (mode == WarpMode::CenterToLeftRight)
            {
                // Center warping: render one center view and reproject it to both eyes.
                const CenterSetup center = buildCenterSetup(
                    frame, extent, rs.warp.centerFovXScale, rs.warp.centerFovYScale, rs.warp.centerZOffsetFactor);
                const auto centerRef =
                    m_Core.renderReference(fg, blackboard, center.camera, center.extent, rs, context.graphSerial);
                leftColor       = m_Core.warpInpaint(fg,
                                               blackboard,
                                               centerRef,
                                               frame.views.eye[0].view,
                                               frame.views.eye[0].proj,
                                               center.camera,
                                               extent,
                                               rs);
                rightColor      = m_Core.warpInpaint(fg,
                                                blackboard,
                                                centerRef,
                                                frame.views.eye[1].view,
                                                frame.views.eye[1].proj,
                                                center.camera,
                                                extent,
                                                rs);
                m_PreviewCenter = centerRef.displayColor;
                m_CenterExtent  = center.extent;
                m_CenterValid   = true;
            }
            else if (mode == WarpMode::None)
            {
                // Both eyes rendered directly.
                FrameGraphBlackboard rbb;
                leftColor =
                    m_Core.renderReference(fg, blackboard, leftCamera, extent, rs, context.graphSerial).displayColor;
                rightColor = m_Core.renderReference(fg, rbb, rightCamera, extent, rs, context.graphSerial).displayColor;
            }
            else // LeftToRight / RightToLeft: render one eye, warp to the other
            {
                const bool     rightToLeft = mode == WarpMode::RightToLeft;
                const uint32_t refEye      = rightToLeft ? 1u : 0u;
                const uint32_t targetEye   = rightToLeft ? 0u : 1u;

                // Wider reference: the reference eye renders a frustum widened toward the target
                // eye. The widened camera is the source camera passed to the warp.
                CameraInfo    refCamera = rightToLeft ? rightCamera : leftCamera;
                vrf::Extent2D refExtent = extent;
                glm::vec4     refCrop {0.0f, 0.0f, 1.0f, 1.0f};
                if (rs.warp.widerReferenceScale > 0.0f)
                {
                    const WiderSetup wider =
                        buildWiderReference(frame, extent, std::min(rs.warp.widerReferenceScale, 1.0f), refEye);
                    refCamera = wider.camera;
                    refExtent = wider.extent;
                    refCrop   = wider.displayCrop;
                }
                const auto reference =
                    m_Core.renderReference(fg, blackboard, refCamera, refExtent, rs, context.graphSerial);
                const auto warped    = m_Core.warpInpaint(fg,
                                                       blackboard,
                                                       reference,
                                                       frame.views.eye[targetEye].view,
                                                       frame.views.eye[targetEye].proj,
                                                       refCamera,
                                                       extent,
                                                       rs);
                leftColor            = rightToLeft ? warped : reference.displayColor;
                rightColor           = rightToLeft ? reference.displayColor : warped;
                m_LeftCrop           = rightToLeft ? glm::vec4 {0.0f, 0.0f, 1.0f, 1.0f} : refCrop;
                m_RightCrop          = rightToLeft ? refCrop : glm::vec4 {0.0f, 0.0f, 1.0f, 1.0f};
                m_PreviewLeftExtent  = rightToLeft ? extent : refExtent; // panels show the whole wide image
                m_PreviewRightExtent = rightToLeft ? refExtent : extent;
            }
            if (mode == WarpMode::None || mode == WarpMode::CenterToLeftRight)
            {
                m_LeftCrop           = {0.0f, 0.0f, 1.0f, 1.0f};
                m_RightCrop          = {0.0f, 0.0f, 1.0f, 1.0f};
                m_PreviewLeftExtent  = extent;
                m_PreviewRightExtent = extent;
            }

            // The headset presents the original FOV, cropped out of a widened reference. The
            // Viewport panel shows the whole image.
            [[maybe_unused]] auto blitLeft = m_Core.blitPass().addPass(
                fg, leftColor, eyeTarget, eyeFormat, encodeGamma, /*targetLayer=*/0u, m_LeftCrop);
            [[maybe_unused]] auto blitRight = m_Core.blitPass().addPass(
                fg, rightColor, eyeTarget, eyeFormat, encodeGamma, /*targetLayer=*/1u, m_RightCrop);

            m_PreviewLeft   = leftColor;
            m_PreviewRight  = rightColor;
            m_PreviewExtent = extent;
            m_GraphValid    = true;
            m_PreviewValid  = true;
        }

        void onRenderDesktop(AppContext& context, FrameGraph& fg, FrameGraphResource /*backbuffer*/) override
        {
            // Eye views into the Viewport panel. This runs in the same graph as onRenderStereo, so
            // the preview handles are valid. Each view is blitted into a persistent target that
            // ImGui samples.
            if (!m_GraphValid)
                return; // no stereo frame this frame: the panel keeps the previous image

            m_LeftView.ensure(context, m_PreviewLeftExtent.width != 0 ? m_PreviewLeftExtent : m_PreviewExtent);
            m_RightView.ensure(context, m_PreviewRightExtent.width != 0 ? m_PreviewRightExtent : m_PreviewExtent);
            m_LeftView.write(fg, m_Core.blitPass(), m_PreviewLeft, "vrLeft");
            m_RightView.write(fg, m_Core.blitPass(), m_PreviewRight, "vrRight");
            if (m_CenterValid)
            {
                m_CenterView.ensure(context, m_CenterExtent); // center may be wider than an eye
                m_CenterView.write(fg, m_Core.blitPass(), m_PreviewCenter, "vrCenter");
            }
        }

        ViewportContent viewportContent() override
        {
            if (!m_PreviewValid)
                return {};
            // Ordered Left [ Center ] Right so the panel tiles them in viewpoint order.
            ViewportContent content;
            content.views.push_back(m_LeftView.labeled("Left"));
            if (m_CenterValid)
                content.views.push_back(m_CenterView.labeled("Center"));
            content.views.push_back(m_RightView.labeled("Right"));
            return content;
        }

        // Drawn in the Controls window, below the Device section.
        void onControlsGui(AppContext&) override
        {
#if defined(VRF_WITH_IMGUI)
            ImGui::SeparatorText("VR");
            if (!m_Core.hasScene())
            {
                ImGui::TextWrapped("No scene loaded (--scene <path.gltf> or "
                                   "--scene-profile <id>).");
                return;
            }
            ImGui::TextDisabled("submeshes: %zu", m_Core.scene().drawItems().size());
#endif
        }

    private:
        StereoPipeline m_Core;

        // Same-graph handles from onRenderStereo for the desktop Viewport preview.
        FrameGraphResource m_PreviewLeft {};
        FrameGraphResource m_PreviewRight {};
        FrameGraphResource m_PreviewCenter {};
        vrf::Extent2D      m_PreviewExtent {};
        // Per-eye panel extents: the reference eye's is wider when the wider reference is on.
        vrf::Extent2D m_PreviewLeftExtent {};
        vrf::Extent2D m_PreviewRightExtent {};
        // Region of the (possibly widened) eye image that the headset presents.
        glm::vec4     m_LeftCrop {0.0f, 0.0f, 1.0f, 1.0f};
        glm::vec4     m_RightCrop {0.0f, 0.0f, 1.0f, 1.0f};
        vrf::Extent2D m_CenterExtent {};      // center view may be wider than an eye (center warp)
        bool          m_GraphValid {false};   // per frame: m_Preview* belong to this graph
        bool          m_PreviewValid {false}; // persistent: the PanelTargets hold an image
        bool          m_CenterValid {false};
        PanelTarget   m_LeftView;
        // World-from-rig transform: the scene spawn pose, the same pose debug mode starts at.
        // Identity until a scene is attached.
        glm::mat4   m_Stage {1.0f};
        PanelTarget m_RightView;
        PanelTarget m_CenterView;
    };

    PVW_REGISTER_MODE("vr", VrMode);
} // namespace pvw
