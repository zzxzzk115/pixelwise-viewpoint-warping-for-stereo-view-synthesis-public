/*
 * Frame graph of a benchmark frame: the camera of the frame, the source view (rendered, or the
 * stored frame of a time-warp configuration), the target eye of the current configuration, and on
 * metric frames the ground-truth eye and the metric pass.
 */
#include <algorithm>
#include <cmath>
#include <utility>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vrf/core/log.hpp>

#include "benchmark_mode.hpp"
#include "headset_jitter.hpp"
#include "wider_reference.hpp"

namespace pvw
{
    void BenchmarkMode::onRenderDesktop(AppContext& context, FrameGraph& fg, FrameGraphResource /*backbuffer*/)
    {
        if (!m_Core.hasScene() || context.shaders.empty() || m_Configs.empty())
            return;

        // Fixed when the run starts (see start()). Before that the preview follows the live
        // extent.
        const vrf::Extent2D extent = m_Started ? m_Extent : resolveExtent(context);
        const float         aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
        CameraInfo          camera;
        camera.zNear              = 0.1f;
        camera.zFar               = 1000.0f;
        const auto&           cam = context.renderSettings.camera;
        const FrustumTangents frustum =
            cam.pinProjection ? cam.projection.eye[0] : FrustumTangents::Symmetric(60.0f, aspect);
        camera.fovY       = frustum.fovYDegrees();
        camera.projection = frustum.projection(camera.zNear, camera.zFar);
        if (cam.pinProjection)
            warnProjectionAspect(frustum, extent, m_WarnedProjectionAspect);
        if (m_HasTrack)
        {
            camera.view = m_Track.viewAt(m_PhaseFrame);
        }
        else
        {
            const glm::vec3 eye = m_OrbitCenter + glm::vec3 {glm::cos(m_OrbitAngle) * m_OrbitRadius,
                                                             m_OrbitHeight,
                                                             glm::sin(m_OrbitAngle) * m_OrbitRadius};
            camera.view         = glm::lookAt(eye, m_OrbitCenter, glm::vec3 {0.0f, 1.0f, 0.0f});
        }
        // Indexed by the per-configuration frame, so every configuration sees the same jitter
        // sequence. Skipped when off: applying a zero jitter is not a bitwise identity.
        if (context.renderSettings.warp.headsetJitter)
            camera.view = applyHeadsetJitter(camera.view, evaluateHeadsetJitter(m_PhaseFrame));
        RenderSettings settings = context.renderSettings;
        // Before the run starts the preview uses the live settings. The index is clamped
        // because m_ConfigIndex is one past the end after a completed interactive run.
        const size_t configIndex = std::min(m_ConfigIndex, m_Configs.size() - 1);
        if (m_Started)
            applyConfig(settings, m_Configs[configIndex]);

        const bool nativeRow = m_Started && m_Configs[configIndex].nativeStereo;
        const bool centre    = settings.warp.mode == WarpMode::CenterToLeftRight && !nativeRow;

        // Time-warping (Sec. V-C): odd frames of the configuration are rendered and stored,
        // even frames are reprojected from the stored frame. The metric phase always scores a
        // reprojected frame.
        const bool timeWarpRow       = m_Started && settings.warp.timeWarp && !nativeRow;
        const bool timeWarpReproject = timeWarpRow && m_Core.hasTimeWarpHistory(0) && m_Core.hasTimeWarpHistory(1) &&
                                       (m_MetricPhase || (m_PhaseFrame % 2u) == 0u);

        CameraInfo      refCamera  = camera;
        vrf::Extent2D   refExtent  = extent;
        FrustumTangents refFrustum = frustum; // the frustum --wider-reference widens
        if (centre)
        {
            const float fx = std::max(settings.warp.centerFovXScale, 1e-3f);
            const float fy = std::max(settings.warp.centerFovYScale, 1e-3f);

            // Center frustum (Sec. V-B): the tangent-space union of both eye frusta, with the
            // paper's alpha (centerFovXScale) applied to the horizontal tangents. For the
            // mirrored asymmetric pair of a headset profile the union half-tangent is the
            // outward half-tangent of an eye, so the ratio of the center width to the eye
            // width is 2*alpha*tan(theta_out)/(tan(theta_out)+tan(theta_in)).
            const FrustumTangents& eyeL = cam.pinProjection ? cam.projection.eye[0] : frustum;
            const FrustumTangents& eyeR = cam.pinProjection ? cam.projection.eye[1] : frustum;
            const FrustumTangents  unionFrustum {std::min(eyeL.left, eyeR.left),
                                                std::max(eyeL.right, eyeR.right),
                                                std::max(eyeL.up, eyeR.up),
                                                std::min(eyeL.down, eyeR.down)};
            const FrustumTangents  centerFrustum {
                unionFrustum.left * fx, unionFrustum.right * fx, unionFrustum.up * fy, unionFrustum.down * fy};

            const float tanHalfX = (frustum.right - frustum.left) * 0.5f;
            const float zOffset  = std::abs(settings.warp.offset) * 0.5f * tanHalfX;
            const float pullBack = zOffset * settings.warp.centerZOffsetFactor;

            const glm::mat4 invView        = glm::inverse(camera.view);
            const glm::vec3 position       = glm::vec3 {invView[3]};
            const glm::vec3 forward        = -glm::normalize(glm::vec3 {invView[2]});
            const glm::vec3 up             = glm::normalize(glm::vec3 {invView[1]});
            const glm::vec3 centerPosition = position - forward * pullBack;

            // Near and far planes stay at the world-space distances the eye cameras use. The
            // pull-back therefore widens the world-space coverage of the center camera without
            // changing the size of its render target.
            refCamera.zNear      = std::max(camera.zNear + pullBack, 1e-4f);
            refCamera.zFar       = camera.zFar + pullBack;
            refCamera.fovY       = centerFrustum.fovYDegrees();
            refCamera.projection = centerFrustum.projection(refCamera.zNear, refCamera.zFar);
            refCamera.view       = glm::lookAt(centerPosition, centerPosition + forward, up);

            // Extent of the center view (the alpha-Resolution of Table I): the eye extent
            // times the ratio of tangent spans, which keeps the angular density of the eye
            // views.
            const float eyeTanW = frustum.right - frustum.left;
            const float eyeTanH = frustum.up - frustum.down;
            const float ctrTanW = centerFrustum.right - centerFrustum.left;
            const float ctrTanH = centerFrustum.up - centerFrustum.down;
            refExtent           = {
                std::max(static_cast<uint32_t>(std::ceil(static_cast<float>(extent.width) * ctrTanW / eyeTanW)), 1u),
                std::max(static_cast<uint32_t>(std::ceil(static_cast<float>(extent.height) * ctrTanH / eyeTanH)), 1u)};
            refFrustum = centerFrustum;
        }

        // --wider-reference (the paper's s, Sec. V-A, Eq. 6) widens the source frustum toward
        // the target view(s), so the band at the frame edge receives source samples instead
        // of becoming a hole. It applies to lateral and center warping. It is not applied to
        // time-warp configurations, whose target is the same eye at a later pose.
        const float widerScale = std::min(settings.warp.widerReferenceScale, 1.0f);
        if (widerScale > 0.0f && timeWarpRow && !std::exchange(m_WarnedTimeWarpWiderRef, true))
            vrf::LogWarning("benchmark: --wider-reference {} is ignored with --time-warp; the "
                            "target is the same eye at a later pose, not the other eye",
                            widerScale);
        if (widerScale > 0.0f && !nativeRow && !timeWarpRow && settings.warp.mode != WarpMode::None)
        {
            const auto wider = buildWiderReference(refCamera,
                                                   refExtent,
                                                   refFrustum,
                                                   centre ? settings.warp.offset * 0.5f : settings.warp.offset,
                                                   widerScale,
                                                   centre ? WidenSide::Both : WidenSide::Right);
            refCamera        = wider.camera;
            refExtent        = wider.extent;
        }

        FrameGraphBlackboard blackboard;
        // A reprojected frame renders nothing; its source is the stored previous frame.
        const auto reference =
            timeWarpReproject ? m_Core.importTimeWarpSource(fg, blackboard, 0, refExtent) :
                                m_Core.renderReference(
                                    fg, blackboard, refCamera, refExtent, context.renderSettings, context.graphSerial);
        const glm::mat4 targetView =
            glm::translate(glm::mat4 {1.0f}, glm::vec3 {-context.renderSettings.warp.offset, 0, 0}) * camera.view;
        const glm::mat4 centreLeftView =
            glm::translate(glm::mat4 {1.0f}, glm::vec3 {settings.warp.offset * 0.5f, 0.0f, 0.0f}) * camera.view;
        const glm::mat4 centreRightView =
            glm::translate(glm::mat4 {1.0f}, glm::vec3 {-settings.warp.offset * 0.5f, 0.0f, 0.0f}) * camera.view;
        // WarpDebug::holeMask is the disocclusion mask of the hole-masked metrics. Collected
        // on metric frames only.
        WarpDebug  warpDebug;
        WarpDebug* debugOut = m_MetricPhase ? &warpDebug : nullptr;
        // A native-stereo configuration renders the target eye through the same reference
        // stage as the source eye, so it adds invocations to the existing profiler zones
        // instead of new pass names. Its metrics are discarded: a rendered eye has no holes.
        FrameGraphResource synthesized;
        // View shown in the Reference panel. On a reprojected frame it is the left eye's
        // warp, which also keeps that eye from being culled from the frame graph.
        FrameGraphResource referencePanel = reference.displayColor;
        if (m_Started && m_Configs[configIndex].nativeStereo)
        {
            CameraInfo targetCamera = camera;
            targetCamera.view       = centre ? centreRightView : targetView;
            FrameGraphBlackboard secondEye;
            synthesized =
                m_Core.renderReference(fg, secondEye, targetCamera, extent, settings, context.graphSerial).displayColor;
        }
        else if (timeWarpRow && !timeWarpReproject)
        {
            // Rendered frame of a time-warp configuration: both eyes are rendered and stored
            // as the source of the reprojected frame that follows.
            CameraInfo targetCamera = camera;
            targetCamera.view       = targetView;
            FrameGraphBlackboard secondEye;
            const auto           second =
                m_Core.renderReference(fg, secondEye, targetCamera, extent, settings, context.graphSerial);
            synthesized = second.displayColor;
            m_Core.storeTimeWarpHistory(fg, reference, refCamera, 0);
            m_Core.storeTimeWarpHistory(fg, second, targetCamera, 1);
        }
        else if (timeWarpReproject)
        {
            // Each eye is reprojected from its own stored image and the pose that image was
            // rendered at, with the trimmed settings.
            RenderSettings lean = settings;
            applyTimeWarpReprojectionTrim(lean);
            referencePanel = m_Core.warpInpaint(fg,
                                                blackboard,
                                                reference,
                                                camera.view,
                                                camera.projection,
                                                m_Core.timeWarpCamera(0),
                                                extent,
                                                lean,
                                                nullptr);
            FrameGraphBlackboard rightBoard;
            const auto           rightSource = m_Core.importTimeWarpSource(fg, rightBoard, 1, extent);
            synthesized                      = m_Core.warpInpaint(fg,
                                             rightBoard,
                                             rightSource,
                                             targetView,
                                             camera.projection,
                                             m_Core.timeWarpCamera(1),
                                             extent,
                                             lean,
                                             debugOut);
        }
        else if (centre)
        {
            const auto pair = m_Core.warpInpaintEyes(fg,
                                                     blackboard,
                                                     reference,
                                                     centreLeftView,
                                                     camera.projection,
                                                     centreRightView,
                                                     camera.projection,
                                                     refCamera,
                                                     extent,
                                                     settings,
                                                     debugOut);
            synthesized     = pair.right;
        }
        else
        {
            // refCamera is the camera the source was rendered with. It differs from `camera`
            // when --wider-reference widened the source frustum.
            synthesized = m_Core.warpInpaint(
                fg, blackboard, reference, targetView, camera.projection, refCamera, extent, settings, debugOut);
        }
        // Ground truth for the metrics: the target eye rendered directly, on metric frames
        // only. `reference` is the source view and cannot serve as ground truth.
        if (m_MetricPhase && m_Metrics)
        {
            CameraInfo targetCamera = camera;
            targetCamera.view       = centre ? centreRightView : targetView;

            FrameGraphBlackboard truthBlackboard;
            const auto           truth = m_Core.renderReference(
                fg, truthBlackboard, targetCamera, extent, context.renderSettings, context.graphSerial);

            // A native-stereo configuration has no hole mask, so no metric pass is added.
            // The ground-truth eye is still rendered, which keeps the untimed work the same
            // for every configuration.
            if (!m_Configs[configIndex].nativeStereo)
                m_Metrics->addPass(fg, truth.displayColor, synthesized, warpDebug.holeMask, extent);
        }

        // Both views go to the Viewport panel.
        m_ReferenceView.ensure(context, extent);
        m_ReferenceView.write(fg, m_Core.blitPass(), referencePanel, "benchReference");
        m_SynthView.ensure(context, extent);
        m_SynthView.write(fg, m_Core.blitPass(), synthesized, "benchSynth");
    }
} // namespace pvw
