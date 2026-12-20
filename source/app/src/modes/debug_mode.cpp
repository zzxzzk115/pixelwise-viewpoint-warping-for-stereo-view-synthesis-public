/*
 * Debug mode: the interactive desktop viewer. Renders the reference view through the shared
 * StereoPipeline, warps and inpaints it according to the shared RenderSettings, and shows the
 * eye views, an optional intermediate and the FLIP error map in the Viewport panel. Also
 * provides the live metrics against the directly rendered target eye and the per-frame flicker
 * CSV.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif
#include <vrf/asset/texture.hpp>
#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_import.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/upload.hpp>

#include "camera_track.hpp"
#include "fps_camera.hpp"
#include "gui/panel_target.hpp"
#include "headset_jitter.hpp"
#include "headset_profiles.hpp"
#include "mode.hpp"
#include "mode_registry.hpp"
#include "passes/metrics_pass.hpp"
#include "scene_spawn.hpp"
#include "stereo_pipeline.hpp"
#include "texture_io.hpp"
#include "wider_reference.hpp"

namespace pvw
{
    namespace
    {
        // Camera pose and render configuration, copied to the clipboard as command-line
        // arguments or as a camera-track keyframe.
        struct PoseSnapshot
        {
            std::string   sceneProfile;
            std::string   areaLightProfile;
            glm::vec3     position {0.0f};
            glm::vec3     forward {0.0f, 0.0f, -1.0f};
            float         yawDeg {0.0f};
            float         pitchDeg {0.0f};
            float         fovYDeg {60.0f};
            vrf::Extent2D extent {0, 0};
            std::string   projectionFlag;
        };

        [[nodiscard]] std::string poseCommandLine(const PoseSnapshot& p)
        {
            char fovFlag[32];
            std::snprintf(fovFlag, sizeof(fovFlag), "--camera-fov %.4g", static_cast<double>(p.fovYDeg));
            char buf[512];
            std::snprintf(buf,
                          sizeof(buf),
                          "--scene-profile %s --area-light-profile %s "
                          "--render-width %u --render-height %u %s "
                          "--camera-pos %.4f %.4f %.4f --camera-yaw %.3f --camera-pitch %.3f",
                          p.sceneProfile.c_str(),
                          p.areaLightProfile.c_str(),
                          p.extent.width,
                          p.extent.height,
                          p.projectionFlag.empty() ? fovFlag : p.projectionFlag.c_str(),
                          p.position.x,
                          p.position.y,
                          p.position.z,
                          p.yawDeg,
                          p.pitchDeg);
            return buf;
        }

        [[nodiscard]] std::string poseTrackLine(const PoseSnapshot& p)
        {
            const glm::vec3 target = p.position + p.forward * 3.0f;
            char            buf[256];
            std::snprintf(buf,
                          sizeof(buf),
                          "%.3f %.3f %.3f  %.3f %.3f %.3f  120 smoothstep",
                          p.position.x,
                          p.position.y,
                          p.position.z,
                          target.x,
                          target.y,
                          target.z);
            return buf;
        }
    } // namespace

    class DebugMode final : public IMode
    {
    public:
        void onAttach(AppContext& context) override
        {
            if (!m_Core.attach(context, context.sceneOverride))
            {
                return; // attach has reported the fatal error
            }
            m_Metrics.emplace(context.device, context.shaders);
            if (!context.cameraTrack.empty())
            {
                std::string trackError;
                m_HasTrack = m_Track.load(context.cameraTrack, trackError);
                if (!m_HasTrack)
                {
                    if (context.actions)
                        context.actions->fatal(trackError);
                    return;
                }
            }
            if (!context.flickerCsv.empty())
            {
                m_FlickerCsv.open(context.flickerCsv, std::ios::trunc);
                if (m_FlickerCsv)
                {
                    m_FlickerCsv << "frame,flicker_frame,flicker_hole,hole_px\n";
                    vrf::LogWarning("flicker csv: the per-frame readback stalls the GPU every frame; "
                                    "the timings of this run are not representative");
                }
                else
                    vrf::LogError("flicker csv: cannot write {}", context.flickerCsv);
            }
            if (!context.metricsCsv.empty())
            {
                m_MetricsCsv.open(context.metricsCsv, std::ios::trunc);
                if (m_MetricsCsv)
                {
                    m_MetricsCsv << "frame,psnr,ssim,flip,rmse,hole_px,hole_psnr,hole_ssim,hole_flip,hole_rmse\n";
                    vrf::LogWarning("metrics csv: the per-frame readback stalls the GPU every frame; "
                                    "the timings of this run are not representative");
                }
                else
                    vrf::LogError("metrics csv: cannot write {}", context.metricsCsv);
            }
            if (!context.holeMask.empty())
            {
                // A run of '#' in the path stands for the frame index, zero-padded to the run's
                // length: the mask of each frame is then loaded before the frame is rendered.
                if (context.holeMask.find('#') != std::string::npos)
                    m_HoleMaskPattern = context.holeMask;
                const std::string first =
                    m_HoleMaskPattern.empty() ? context.holeMask : maskPathFor(m_HoleMaskPattern, 0);
                if (const std::string failure = loadSharedMask(context.device, first); !failure.empty())
                {
                    if (context.actions)
                        context.actions->fatal(failure);
                    return;
                }
            }

            // Same spawn pose as vr mode (scene_spawn.hpp).
            const glm::vec3     boundsMin = m_Core.scene().boundsMin();
            const glm::vec3     boundsMax = m_Core.scene().boundsMax();
            const glm::vec3     center    = (boundsMin + boundsMax) * 0.5f;
            const glm::vec3     size      = boundsMax - boundsMin;
            const float         radius    = glm::length(size) * 0.5f;
            const SceneProfile* profile   = FindSceneProfile(context.sceneProfile);
            const bool          curated = context.sceneOverride.empty() && profile != nullptr && profile->curatedSpawn;
            const SceneSpawn    spawn   = SpawnFor(context.sceneOverride, context.sceneProfile, boundsMin, boundsMax);

            m_Camera.setPosition(spawn.eye);
            m_Camera.lookAt(spawn.target);
            // An explicit viewpoint overrides the spawn pose. The position is set before the
            // angles because lookAt derives yaw and pitch from the position.
            if (context.cameraPosition)
            {
                m_Camera.setPosition(*context.cameraPosition);
                m_Camera.lookAt(spawn.target);
            }
            if (context.cameraYawDeg)
                m_Camera.setYawDegrees(*context.cameraYawDeg);
            if (context.cameraPitchDeg)
                m_Camera.setPitchDegrees(*context.cameraPitchDeg);
            if (context.cameraFovYDeg)
                m_FovYDegrees = std::max(*context.cameraFovYDeg, 1e-2f);
            m_SceneProfile     = context.sceneProfile;
            m_AreaLightProfile = context.areaLightProfile.empty() ? "vr" : context.areaLightProfile;
            m_Camera.setSpeed(curated ? 4.0f : glm::clamp(radius * 0.25f, 0.5f, 20.0f));
        }

        void onDetach(AppContext& context) override
        {
            m_LeftView.reset(context);
            m_CenterView.reset(context);
            m_RightView.reset(context);
            m_DebugView.reset(context);
            m_ErrorMapView.reset(context);
            m_HasErrorMap = false;
            m_HoleMaskView.reset(context);
            m_HasHoleMaskView = false;
            m_SharedMask.reset();
            m_HoleMaskPattern.clear();
            m_LoadedMaskFrame = 0;
            if (m_FlickerCsv.is_open())
                m_FlickerCsv.close();
            m_FlickerPrev = {};
            if (m_MetricsCsv.is_open())
                m_MetricsCsv.close();
            m_Metrics.reset();
            m_MetricState     = MetricState::Idle;
            m_MetricWait      = 0;
            m_MetricCountdown = 0;
            m_Live            = {};
            m_LoggedOnce      = false;
            m_Core.detach(context);
        }

        void onUpdate(AppContext& context) override
        {
            if (context.viewportInteract) // camera input only while the Viewport owns it
            {
                m_Camera.update(context.deltaSeconds);
            }
            m_LeftView.processSave(context);
            m_CenterView.processSave(context);
            m_RightView.processSave(context);
            m_DebugView.processSave(context);

            updateLiveMetrics(context);
        }

        // True when the latest measurement differs from the last logged one: by more than 1 %
        // relative in frame FLIP, hole FLIP or frame PSNR, or in the hole count. A relative
        // threshold is used because the figures vary slightly between samples even with a static
        // camera.
        [[nodiscard]] bool worthLogging()
        {
            const ImageMetrics& m     = m_Live.metrics;
            const auto          moved = [](const double a, const double b) {
                return std::abs(a - b) > 0.01 * std::max(std::abs(b), 1e-9);
            };
            if (m_LoggedOnce && !moved(m.flip.frame, m_LoggedFlipFrame) && !moved(m.flip.hole, m_LoggedFlipHole) &&
                !moved(m.psnr.frame, m_LoggedPsnrFrame) && m.holePixels == m_LoggedHoles)
                return false;
            m_LoggedOnce      = true;
            m_LoggedFlipFrame = m.flip.frame;
            m_LoggedFlipHole  = m.flip.hole;
            m_LoggedPsnrFrame = m.psnr.frame;
            m_LoggedHoles     = m.holePixels;
            return true;
        }

        // Samples the reconstruction quality on an interval. The result is read back a few
        // frames after submission instead of waiting for the GPU, so sampling does not stall the
        // frame.
        void updateLiveMetrics(const AppContext& context)
        {
            const RenderSettings& rs = context.renderSettings;
            if (!m_Metrics || !rs.debug.liveMetrics || rs.warp.mode == WarpMode::None)
            {
                // m_Live is kept: the last measurement stays on screen, labelled with its age,
                // after sampling is switched off.
                m_MetricState = MetricState::Idle;
                m_MetricWait  = 0;
                m_Live.active = false;
                return;
            }
            m_Live.active = true;
            if (m_Live.metrics.valid && m_Live.framesAgo < UINT32_MAX)
                ++m_Live.framesAgo;

            // Per-frame flicker: the running totals are differenced against the previous frame's.
            // A decrease means the accumulator restarted its sequence; the totals are then
            // resynchronized without writing a line. The frame column is the index of the frame
            // whose pass has just completed, which is also its number in --dump-sequence.
            if (m_FlickerCsv.is_open())
            {
                context.device.WaitIdle();
                const auto raw = m_Metrics->readFlickerRaw();
                if (raw.valid)
                {
                    const double dSum  = raw.sumFrame - m_FlickerPrev.sumFrame;
                    const double dCnt  = raw.cntFrame - m_FlickerPrev.cntFrame;
                    const double dSumH = raw.sumHole - m_FlickerPrev.sumHole;
                    const double dCntH = raw.cntHole - m_FlickerPrev.cntHole;
                    if (m_FlickerPrev.valid && dCnt > 0.0 && dSum >= 0.0)
                    {
                        m_FlickerCsv << (m_FrameIndex - 1) << ',' << dSum / (3.0 * dCnt) << ','
                                     << (dCntH > 0.0 ? dSumH / (3.0 * dCntH) : 0.0) << ','
                                     << static_cast<uint64_t>(dCntH) << '\n';
                    }
                    m_FlickerPrev = raw;
                }
            }

            // Per-frame scores: every frame is scored, and the scores are read back on the next
            // update after waiting for the GPU. The frame column is the index of the scored frame,
            // as in the flicker CSV and --dump-sequence.
            if (m_MetricsCsv.is_open())
            {
                if (m_MetricState == MetricState::Waiting)
                {
                    context.device.WaitIdle();
                    m_Live.metrics        = m_Metrics->read();
                    m_Live.framesAgo      = 0;
                    const ImageMetrics& m = m_Live.metrics;
                    if (m.valid)
                    {
                        m_MetricsCsv << m_MetricFrame << ',' << m.psnr.frame << ',' << m.ssim.frame << ','
                                     << m.flip.frame << ',' << m.rmse.frame << ',' << m.holePixels << ',' << m.psnr.hole
                                     << ',' << m.ssim.hole << ',' << m.flip.hole << ',' << m.rmse.hole << '\n';
                    }
                }
                // A per-frame mask is replaced only once the GPU is idle, as the frame that
                // used the previous one may still be in flight otherwise.
                if (!m_HoleMaskPattern.empty() && m_LoadedMaskFrame != m_FrameIndex)
                {
                    context.device.WaitIdle();
                    const std::string path = maskPathFor(m_HoleMaskPattern, m_FrameIndex);
                    if (const std::string failure = loadSharedMask(context.device, path, /*quiet*/ true);
                        !failure.empty())
                    {
                        if (context.actions)
                            context.actions->fatal(failure);
                        return;
                    }
                    m_LoadedMaskFrame = m_FrameIndex;
                }
                m_MetricState = MetricState::Record; // consumed by the next onRenderDesktop
                return;
            }

            if (m_MetricState == MetricState::Waiting)
            {
                if (++m_MetricWait >= kMetricReadbackDelay)
                {
                    m_Live.metrics   = m_Metrics->read();
                    m_Live.framesAgo = 0;
                    // Logged only when --live-metrics set liveMetricsLog and the figures have
                    // changed. The GUI checkbox alone does not log.
                    const bool log = m_Live.metrics.valid && rs.debug.liveMetricsLog && worthLogging();
                    if (log)
                        vrf::LogInfo("quality: frame FLIP {:.4f} SSIM {:.4f} PSNR {:.2f} RMSE {:.3f}"
                                     " | hole FLIP {:.4f} SSIM {:.4f} PSNR {:.2f} RMSE {:.3f}"
                                     " | holes {} px",
                                     m_Live.metrics.flip.frame,
                                     m_Live.metrics.ssim.frame,
                                     m_Live.metrics.psnr.frame,
                                     m_Live.metrics.rmse.frame,
                                     m_Live.metrics.flip.hole,
                                     m_Live.metrics.ssim.hole,
                                     m_Live.metrics.psnr.hole,
                                     m_Live.metrics.rmse.hole,
                                     m_Live.metrics.holePixels);
                    // Flicker is a running mean over the sequence, not a figure for the sampled
                    // frame, so it is logged on its own line.
                    if (log && m_Live.metrics.flickerFrames > 0)
                        vrf::LogInfo("flicker: frame {:.5f} | hole {:.5f} | over {} frame pairs",
                                     m_Live.metrics.flicker.frame,
                                     m_Live.metrics.flicker.hole,
                                     m_Live.metrics.flickerFrames);
                    m_MetricState = MetricState::Idle;
                    m_MetricWait  = 0;
                    // Longer than the readback delay, so the next measurement does not overwrite
                    // a buffer that has not been read yet.
                    m_MetricCountdown = std::max(rs.debug.liveMetricsInterval, kMetricReadbackDelay + 1u);
                }
            }
            else if (m_MetricCountdown == 0)
            {
                m_MetricState = MetricState::Record; // consumed by the next onRenderDesktop
            }
            else
            {
                --m_MetricCountdown;
            }
        }

        void onRenderDesktop(AppContext& context, FrameGraph& fg, FrameGraphResource /*backbuffer*/) override
        {
            if (!m_Core.hasScene() || context.shaders.empty())
            {
                return;
            }

            // Render resolution, in order of precedence: --render-width/height, the headset
            // profile, the Viewport panel's debounced size (the image is then shown 1:1), and the
            // window until the panel reports a size.
            const auto extent = resolveRenderExtent(context, viewportOrWindow(context));
            m_LastExtent      = extent; // reported by the pose copy

            FrameGraphBlackboard blackboard;

            // Free-fly camera, or the camera track when one is loaded.
            CameraInfo camera;
            camera.zNear                 = 0.1f;
            camera.zFar                  = 1000.0f;
            const float           aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
            const auto&           cam    = context.renderSettings.camera;
            const FrustumTangents frustum =
                cam.pinProjection ?
                    cam.projection.eye[context.renderSettings.warp.mode == WarpMode::RightToLeft ? 1 : 0] :
                    FrustumTangents::Symmetric(m_FovYDegrees, aspect);
            camera.fovY       = frustum.fovYDegrees();
            camera.projection = frustum.projection(camera.zNear, camera.zFar);
            if (cam.pinProjection)
                warnProjectionAspect(frustum, extent, m_WarnedProjectionAspect);
            m_ProjectionFlag = cam.pinProjection && cam.sourceProfile >= 0 ?
                                   std::string {"--headset-profile "} + kHeadsetProfiles[cam.sourceProfile].id :
                                   std::string {};
            if (m_HasTrack)
            {
                // Frame-indexed keyframe path (--camera-track), identical across runs.
                camera.view = m_Track.viewAt(m_FrameIndex);
            }
            else
            {
                camera.view = m_Camera.viewMatrix();
            }

            const RenderSettings& rs = context.renderSettings;
            // The jitter is applied to the head pose before the eyes are derived from it, so both
            // eyes move rigidly. Skipped when off: the quaternion round trip is not a bitwise
            // identity.
            if (rs.warp.headsetJitter)
                camera.view = applyHeadsetJitter(camera.view, evaluateHeadsetJitter(m_FrameIndex));
            ++m_FrameIndex;

            FrameGraphResource leftColor {-1};
            FrameGraphResource centerColor {-1};
            FrameGraphResource rightColor {-1};
            // The synthesized eye the live metrics score, and the pose its ground truth needs.
            // Both branches below fill these; -1 means there is nothing to score this frame.
            FrameGraphResource        metricSynth {-1};
            glm::mat4                 metricTargetView {1.0f};
            StereoPipeline::WarpDebug warpDebug;
            // Crop that maps a source rendered with a wider frustum back to its native field of
            // view for display. Identity unless --wider-reference is on.
            glm::vec4 leftCrop {0.0f, 0.0f, 1.0f, 1.0f};
            glm::vec4 rightCrop {0.0f, 0.0f, 1.0f, 1.0f};
            m_ShowCenter = false;
            m_ShowDebug  = false;

            if (rs.warp.mode == WarpMode::CenterToLeftRight)
            {
                // Center warping (Sec. V-B), with two constructions of the center view.
                //
                // With --wider-reference the center camera stays at the head center. Each eye is
                // displaced by offset/2 from it, so at scale 1 the frustum widens by
                // (offset/2)/zNear in tangent space on each side. The width grows by the matching
                // tangent ratio, which keeps the angular density of the eye views.
                //
                // Otherwise the eye frustum is scaled by centerFovXScale and centerFovYScale and
                // the camera is pulled back along its forward axis by centerZOffsetFactor.
                if (rs.warp.widerReferenceScale > 0.0f)
                {
                    const auto wider = buildWiderReference(camera,
                                                           extent,
                                                           frustum,
                                                           rs.warp.offset * 0.5f,
                                                           std::min(rs.warp.widerReferenceScale, 1.0f),
                                                           WidenSide::Both);
                    const auto center =
                        m_Core.renderReference(fg, blackboard, wider.camera, wider.extent, rs, context.graphSerial);
                    const glm::mat4 leftView =
                        glm::translate(glm::mat4 {1.0f}, glm::vec3 {rs.warp.offset * 0.5f, 0.0f, 0.0f}) * camera.view;
                    const glm::mat4 rightView =
                        glm::translate(glm::mat4 {1.0f}, glm::vec3 {-rs.warp.offset * 0.5f, 0.0f, 0.0f}) * camera.view;

                    const auto pair  = m_Core.warpInpaintEyes(fg,
                                                             blackboard,
                                                             center,
                                                             leftView,
                                                             camera.projection,
                                                             rightView,
                                                             camera.projection,
                                                             wider.camera,
                                                             extent,
                                                             rs,
                                                             &warpDebug);
                    leftColor        = pair.left;
                    rightColor       = pair.right;
                    centerColor      = center.displayColor;
                    m_CenterCrop     = wider.displayCrop;
                    m_ShowCenter     = true;
                    metricTargetView = rs.debug.centerLeftEye ? leftView : rightView;
                    metricSynth      = rs.debug.centerLeftEye ? pair.left : pair.right;
                }
                else
                {
                    const float           fx = std::max(rs.warp.centerFovXScale, 1e-3f);
                    const float           fy = std::max(rs.warp.centerFovYScale, 1e-3f);
                    const FrustumTangents centerFrustum {
                        frustum.left * fx, frustum.right * fx, frustum.up * fy, frustum.down * fy};
                    const float tanHalfX = (frustum.right - frustum.left) * 0.5f;
                    const float zOffset  = std::abs(rs.warp.offset) * 0.5f * tanHalfX;

                    const glm::mat4 invView        = glm::inverse(camera.view);
                    const glm::vec3 position       = glm::vec3 {invView[3]};
                    const glm::vec3 forward        = -glm::normalize(glm::vec3 {invView[2]});
                    const glm::vec3 up             = glm::normalize(glm::vec3 {invView[1]});
                    const glm::vec3 centerPosition = position - forward * (zOffset * rs.warp.centerZOffsetFactor);

                    CameraInfo  centerCamera     = camera;
                    const float baseAspect       = frustum.tangentAspect();
                    const float centerAspect     = centerFrustum.tangentAspect();
                    const float nearForSameSize  = camera.zNear * (centerAspect / baseAspect);
                    const float centerNearOffset = (camera.zNear + zOffset) - nearForSameSize;
                    centerCamera.zNear = std::max(camera.zNear + centerNearOffset * rs.warp.centerZOffsetFactor, 1e-4f);
                    centerCamera.zFar  = camera.zFar - camera.zNear + centerCamera.zNear;
                    centerCamera.fovY  = centerFrustum.fovYDegrees();
                    centerCamera.projection = centerFrustum.projection(centerCamera.zNear, centerCamera.zFar);
                    centerCamera.view       = glm::lookAt(centerPosition, centerPosition + forward, up);

                    const float centerHeight = static_cast<float>(extent.height) * centerCamera.zNear / camera.zNear;
                    const vrf::Extent2D centerExtent {
                        std::max(static_cast<uint32_t>(std::ceil(centerHeight * centerAspect)), 1u),
                        std::max(static_cast<uint32_t>(std::ceil(centerHeight)), 1u),
                    };

                    if (centerExtent.width != m_LoggedCenterExtent.width ||
                        centerExtent.height != m_LoggedCenterExtent.height)
                    {
                        vrf::LogInfo("pvw: center view {} x {}", centerExtent.width, centerExtent.height);
                        m_LoggedCenterExtent = centerExtent;
                    }
                    const auto center =
                        m_Core.renderReference(fg, blackboard, centerCamera, centerExtent, rs, context.graphSerial);
                    const glm::mat4 leftView =
                        glm::translate(glm::mat4 {1.0f}, glm::vec3 {rs.warp.offset * 0.5f, 0.0f, 0.0f}) * camera.view;
                    const glm::mat4 rightView =
                        glm::translate(glm::mat4 {1.0f}, glm::vec3 {-rs.warp.offset * 0.5f, 0.0f, 0.0f}) * camera.view;
                    const auto pair  = m_Core.warpInpaintEyes(fg,
                                                             blackboard,
                                                             center,
                                                             leftView,
                                                             camera.projection,
                                                             rightView,
                                                             camera.projection,
                                                             centerCamera,
                                                             extent,
                                                             rs,
                                                             &warpDebug);
                    leftColor        = pair.left;
                    rightColor       = pair.right;
                    centerColor      = center.displayColor;
                    m_CenterCrop     = {0.0f, 0.0f, 1.0f, 1.0f};
                    m_ShowCenter     = true;
                    metricTargetView = rs.debug.centerLeftEye ? leftView : rightView;
                    metricSynth      = rs.debug.centerLeftEye ? pair.left : pair.right;
                }
            }
            else
            {
                // Lateral warping (Sec. V-A). The free camera is the reference eye; the
                // synthesized view is to its right for LeftToRight and to its left for RightToLeft.
                const bool  rightToLeft = rs.warp.mode == WarpMode::RightToLeft;
                const float lateral     = rightToLeft ? rs.warp.offset : -rs.warp.offset;

                // --wider-reference: render the source eye with a frustum widened toward the
                // target (Eq. 6).
                CameraInfo    refCamera = camera;
                vrf::Extent2D refExtent = extent;
                if (rs.warp.widerReferenceScale > 0.0f && rs.warp.mode != WarpMode::None)
                {
                    const auto wider                     = buildWiderReference(camera,
                                                           extent,
                                                           frustum,
                                                           rs.warp.offset,
                                                           std::min(rs.warp.widerReferenceScale, 1.0f),
                                                           rightToLeft ? WidenSide::Left : WidenSide::Right);
                    refCamera                            = wider.camera;
                    refExtent                            = wider.extent;
                    (rightToLeft ? rightCrop : leftCrop) = wider.displayCrop;
                }

                const auto reference =
                    m_Core.renderReference(fg, blackboard, refCamera, refExtent, rs, context.graphSerial);
                const glm::mat4 targetView =
                    glm::translate(glm::mat4 {1.0f}, glm::vec3 {lateral, 0.0f, 0.0f}) * camera.view;
                if (rs.warp.mode == WarpMode::None)
                {
                    FrameGraphBlackboard rightBlackboard;
                    CameraInfo           rightCamera = camera;
                    rightCamera.view                 = targetView;
                    leftColor                        = reference.displayColor;
                    rightColor =
                        m_Core.renderReference(fg, rightBlackboard, rightCamera, extent, rs, context.graphSerial)
                            .displayColor;
                }
                else
                {
                    // The target projection stays the native one. Only refCamera, the source
                    // camera the warp reads through, carries the widened frustum, and `extent`
                    // keeps the output on the native target grid.
                    const auto warped = m_Core.warpInpaint(
                        fg, blackboard, reference, targetView, camera.projection, refCamera, extent, rs, &warpDebug);
                    leftColor        = rightToLeft ? warped : reference.displayColor;
                    rightColor       = rightToLeft ? reference.displayColor : warped;
                    metricTargetView = targetView;
                    metricSynth      = warped;
                }
            }

            // Live quality (off by default; RenderSettings::debug.liveMetrics). The ground truth
            // is the target view rendered directly. Flicker differences consecutive frames, so
            // with --flicker-csv the ground truth is rendered every frame instead of once per
            // sampling interval.
            const bool wantFlicker = m_FlickerCsv.is_open() && rs.debug.liveMetrics;
            const bool wantSample  = m_MetricState == MetricState::Record;
            // With --hole-mask the hole-region scores use the loaded mask, which must match the
            // render extent; the method's own mask is still shown and dumped.
            const bool maskFits = !m_SharedMask || (m_SharedMask->fg.GetExtent().width == extent.width &&
                                                    m_SharedMask->fg.GetExtent().height == extent.height);
            if (!maskFits && !m_MaskMismatchLogged)
            {
                vrf::LogError("hole mask: {}x{} does not match the render extent {}x{}; no metrics are taken",
                              m_SharedMask->fg.GetExtent().width,
                              m_SharedMask->fg.GetExtent().height,
                              extent.width,
                              extent.height);
                m_MaskMismatchLogged = true;
            }
            if (m_Metrics && metricSynth >= 0 && warpDebug.holeMask >= 0 && maskFits && (wantSample || wantFlicker))
            {
                const FrameGraphResource scoreMask =
                    m_SharedMask ? vrf::fg::importTexture(fg, "SharedHoleMask", &m_SharedMask->fg) : warpDebug.holeMask;
                CameraInfo truthCamera = camera;
                truthCamera.view       = metricTargetView;

                FrameGraphBlackboard truthBlackboard;
                const auto           truth =
                    m_Core.renderReference(fg, truthBlackboard, truthCamera, extent, rs, context.graphSerial);
                // Added before addPass: the readback is part of addPass's last reduction and has
                // to see this frame's flicker slots.
                if (wantFlicker)
                    m_Metrics->addFlickerPass(fg,
                                              truth.displayColor,
                                              metricSynth,
                                              scoreMask,
                                              extent,
                                              m_FrameIndex,
                                              /*recordReadback*/ true);
                if (wantSample)
                {
                    const auto errorMap = m_Metrics->addPass(
                        fg, truth.displayColor, metricSynth, scoreMask, extent, rs.debug.errorMapView);
                    if (errorMap >= 0)
                    {
                        // The panel target is persistent, so the view and --dump-view Error keep
                        // the last sample between sampling frames.
                        m_ErrorMapView.ensure(context, extent);
                        m_ErrorMapView.write(fg, m_Core.blitPass(), errorMap, "dbgErrorMap");
                        m_HasErrorMap = true;
                        // The method's own hole mask, red where a pixel was a hole before
                        // inpainting; --dump-intermediates writes it as hole_mask.bmp.
                        m_HoleMaskView.ensure(context, extent);
                        m_HoleMaskView.write(
                            fg, m_Core.blitPass(), warpDebug.holeMask, "dbgHoleMask", {}, /*gammaCorrection*/ false);
                        m_HasHoleMaskView = true;
                    }
                    m_MetricState = MetricState::Waiting;
                    m_MetricWait  = 0;
                    m_MetricFrame = m_FrameIndex - 1;
                }
            }
            else if (m_MetricState == MetricState::Record)
            {
                // Nothing to score this frame (no warp output or no hole mask). Return to Idle
                // instead of retrying every frame.
                m_MetricState     = MetricState::Idle;
                m_MetricCountdown = std::max(rs.debug.liveMetricsInterval, kMetricReadbackDelay + 1u);
            }

            m_LeftView.ensure(context, extent);
            m_RightView.ensure(context, extent);
            // The panels stay at the native extent. A wider reference is cropped back to its
            // native field of view, which is what the panel and --dump-view show.
            m_LeftView.write(fg, m_Core.blitPass(), leftColor, "dbgLeft", {}, true, leftCrop);
            m_RightView.write(fg, m_Core.blitPass(), rightColor, "dbgRight", {}, true, rightCrop);
            if (m_ShowCenter)
            {
                m_CenterView.ensure(context, extent);
                m_CenterView.write(fg, m_Core.blitPass(), centerColor, "dbgCenter", {}, true, m_CenterCrop);
            }

            const bool warpActive = rs.warp.mode != WarpMode::None;
            m_ShowDebug           = false;
            FrameGraphResource debugColor {-1};
            bool               debugOverlay = false;
            switch (rs.debug.intermediateView)
            {
                case IntermediateView::WarpForwardDepth:
                    if (warpActive && warpDebug.unfilledDepth >= 0 && warpDebug.unfilledHoleMask >= 0)
                        debugColor = m_Core.debugViewPass().addFigureDepthPass(
                            fg, warpDebug.unfilledDepth, warpDebug.unfilledHoleMask, extent, camera.zNear, camera.zFar);
                    else if (warpActive && warpDebug.forwardDepth >= 0 && warpDebug.holeMask >= 0)
                        debugColor = m_Core.debugViewPass().addFigureDepthPass(
                            fg, warpDebug.forwardDepth, warpDebug.holeMask, extent, camera.zNear, camera.zFar);
                    break;
                case IntermediateView::WarpFilledDepth:
                    if (warpActive && rs.disocclusion.depthFilling && warpDebug.forwardDepth >= 0 &&
                        warpDebug.holeMask >= 0)
                        debugColor = m_Core.debugViewPass().addFigureDepthPass(
                            fg, warpDebug.forwardDepth, warpDebug.holeMask, extent, camera.zNear, camera.zFar, false);
                    break;
                case IntermediateView::WarpCorrectedDepth:
                    if (warpActive && rs.warp.method != WarpMethod::Graphics && rs.disocclusion.depthFilling &&
                        rs.inpaint.depthAware && warpDebug.warped >= 0 && warpDebug.holeMask >= 0)
                        debugColor = m_Core.debugViewPass().addFigureDepthPass(
                            fg, warpDebug.warped, warpDebug.holeMask, extent, camera.zNear, camera.zFar, false, true);
                    break;
                case IntermediateView::WarpBackward:
                    if (warpActive && warpDebug.warped >= 0)
                        debugColor = m_Core.debugViewPass().addPass(fg, warpDebug.warped, extent);
                    break;
                case IntermediateView::WarpBackwardHoles:
                    if (warpActive && warpDebug.warped >= 0 && warpDebug.holeMask >= 0)
                    {
                        debugColor =
                            m_Core.debugViewPass().addHoleOverlayPass(fg, warpDebug.warped, warpDebug.holeMask, extent);
                        debugOverlay = true;
                    }
                    break;
                case IntermediateView::PullPushResult:
                    if (warpActive && warpDebug.inpainted >= 0)
                        debugColor = m_Core.debugViewPass().addPass(fg, warpDebug.inpainted, extent);
                    break;
                case IntermediateView::WarpWriteCount:
                    // Copied without gamma correction, so an 8-bit dump holds the counts.
                    if (warpActive && warpDebug.writeCount >= 0)
                        debugColor = warpDebug.writeCount;
                    break;
                default:
                    break;
            }
            if (debugColor >= 0)
            {
                m_DebugView.ensure(context, extent);
                m_DebugView.write(fg, m_Core.blitPass(), debugColor, "dbgIntermediate", {}, debugOverlay);
                m_DebugLabel = kIntermediateViews[static_cast<size_t>(rs.debug.intermediateView)];
                m_ShowDebug  = true;
            }
        }

        [[nodiscard]] PoseSnapshot poseSnapshot() const
        {
            return {m_SceneProfile,
                    m_AreaLightProfile,
                    m_Camera.position(),
                    m_Camera.forward(),
                    m_Camera.yawDegrees(),
                    m_Camera.pitchDegrees(),
                    m_FovYDegrees,
                    m_LastExtent,
                    m_ProjectionFlag};
        }

        void copyPose(const bool asTrackLine)
        {
#if defined(VRF_WITH_IMGUI)
            const PoseSnapshot p    = poseSnapshot();
            const std::string  text = asTrackLine ? poseTrackLine(p) : poseCommandLine(p);
            ImGui::SetClipboardText(text.c_str());
            vrf::LogInfo("pvw: pose copied: {}", text);
            m_CopyToastFrames = 120;
#endif
        }

        void onGui(AppContext&) override
        {
#if defined(VRF_WITH_IMGUI)
            if (!m_Core.hasScene())
                return;
            if (ImGui::IsKeyPressed(ImGuiKey_F8, false) && !ImGui::GetIO().WantTextInput)
                copyPose(false);
            if (!m_ShowPoseOverlay)
                return;

            const PoseSnapshot   p            = poseSnapshot();
            const ImGuiViewport* mainViewport = ImGui::GetMainViewport();
            ImGui::SetNextWindowViewport(mainViewport->ID);
            ImGui::SetNextWindowBgAlpha(0.55f);
            ImGui::SetNextWindowPos(
                ImVec2 {mainViewport->WorkPos.x + 16.0f, mainViewport->WorkPos.y + mainViewport->WorkSize.y - 150.0f},
                ImGuiCond_FirstUseEver);
            if (ImGui::Begin("Camera pose",
                             &m_ShowPoseOverlay,
                             ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoFocusOnAppearing |
                                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNav))
            {
                ImGui::Text("pos  %.3f  %.3f  %.3f", p.position.x, p.position.y, p.position.z);
                ImGui::Text("yaw  %.2f   pitch %.2f   fov %.4g", p.yawDeg, p.pitchDeg, p.fovYDeg);
                ImGui::TextDisabled("%s | %s | %ux%u",
                                    p.sceneProfile.c_str(),
                                    p.areaLightProfile.c_str(),
                                    p.extent.width,
                                    p.extent.height);
                if (ImGui::Button("Copy pose (F8)"))
                    copyPose(false);
                ImGui::SameLine();
                if (ImGui::Button("Copy as .track line"))
                    copyPose(true);
                if (m_CopyToastFrames > 0)
                {
                    --m_CopyToastFrames;
                    ImGui::TextColored(ImVec4 {0.4f, 1.0f, 0.4f, 1.0f}, "copied to clipboard");
                }
            }
            ImGui::End();
#endif
        }

        void onControlsGui(AppContext&) override
        {
#if defined(VRF_WITH_IMGUI)
            ImGui::SeparatorText("Debug");
            if (!m_Core.hasScene())
            {
                ImGui::TextWrapped("No scene loaded (--scene <path.gltf> or "
                                   "--scene-profile <id>).");
                return;
            }
            ImGui::TextDisabled("RMB look | WASD/QE move | Shift boost | wheel speed (%.1f m/s)", m_Camera.speed());
            // Numeric pose editing, for entering an exact pose.
            glm::vec3 position = m_Camera.position();
            if (ImGui::DragFloat3("Position", &position.x, 0.02f))
                m_Camera.setPosition(position);
            float yaw   = m_Camera.yawDegrees();
            float pitch = m_Camera.pitchDegrees();
            if (ImGui::DragFloat("Yaw", &yaw, 0.25f, -360.0f, 360.0f, "%.1f deg"))
                m_Camera.setYawDegrees(yaw);
            if (ImGui::DragFloat("Pitch", &pitch, 0.25f, -89.0f, 89.0f, "%.1f deg"))
                m_Camera.setPitchDegrees(pitch);

            if (ImGui::Button("Copy pose to clipboard (F8)"))
                copyPose(false);
            ImGui::SameLine();
            if (ImGui::Button("Copy as .track keyframe"))
                copyPose(true);
            ImGui::Checkbox("Pose overlay", &m_ShowPoseOverlay);
            ImGui::TextDisabled("the clipboard receives the pose as pvw command-line arguments");
            ImGui::TextDisabled("submeshes: %zu", m_Core.scene().drawItems().size());
            ImGui::TextDisabled("(lighting, warp and inpaint settings: Render Settings panel)");
#endif
        }

        ViewportContent viewportContent() override
        {
            if (!m_Core.hasScene())
            {
                return {};
            }
            ViewportContent content;
            content.views.push_back(m_LeftView.labeled("Left"));
            if (m_ShowCenter)
                content.views.push_back(m_CenterView.labeled("Center reference"));
            content.views.push_back(m_RightView.labeled("Right"));
            if (m_ShowDebug)
                content.views.push_back(m_DebugView.labeled(m_DebugLabel));
            if (m_HasErrorMap)
                content.views.push_back(m_ErrorMapView.labeled("Error map (FLIP)"));
            if (m_HasHoleMaskView)
                content.views.push_back(m_HoleMaskView.labeled("Hole mask"));
            return content;
        }

    private:
        [[nodiscard]] LiveMetrics liveMetrics() const override { return m_Live; }

        StereoPipeline m_Core; // reference render, warp and pull-push inpainting

        // Live reconstruction quality: Idle -> Record (the next render adds the passes) ->
        // Waiting (the readback buffer is filling) -> Idle.
        enum class MetricState
        {
            Idle,
            Record,
            Waiting
        };
        // Frames between recording the readback copy and mapping it. Must exceed frames-in-flight.
        static constexpr uint32_t kMetricReadbackDelay = 4;

        std::optional<MetricsPass> m_Metrics;
        LiveMetrics                m_Live;
        MetricState                m_MetricState {MetricState::Idle};
        bool                       m_LoggedOnce {false};
        double                     m_LoggedFlipFrame {0.0}, m_LoggedFlipHole {0.0}, m_LoggedPsnrFrame {0.0};
        uint64_t                   m_LoggedHoles {0};
        uint32_t                   m_MetricWait {0};
        uint32_t                   m_MetricCountdown {0};

        PanelTarget m_LeftView;
        PanelTarget m_CenterView;
        PanelTarget m_RightView;
        PanelTarget m_DebugView;
        PanelTarget m_ErrorMapView;
        bool        m_HasErrorMap {false}; // a sample has been written since attach
        PanelTarget m_HoleMaskView;
        bool        m_HasHoleMaskView {false};

        // --hole-mask: the mask of the hole-region scores, red channel above 127 at a hole.
        std::shared_ptr<LtcLut> m_SharedMask;
        bool                    m_MaskMismatchLogged {false};

        // --hole-mask with a run of '#': the per-frame mask path, and the frame whose mask is loaded.
        std::string m_HoleMaskPattern;
        uint32_t    m_LoadedMaskFrame {0};

        [[nodiscard]] static std::string maskPathFor(std::string pattern, const uint32_t frame)
        {
            const size_t begin  = pattern.find('#');
            const size_t end    = pattern.find_first_not_of('#', begin);
            const size_t width  = (end == std::string::npos ? pattern.size() : end) - begin;
            std::string  digits = std::to_string(frame);
            if (digits.size() < width)
                digits.insert(0, width - digits.size(), '0');
            return pattern.replace(begin, width, digits);
        }

        // Loads the --hole-mask BMP. Returns the failure reason, empty on success.
        std::string loadSharedMask(vrf::RenderDevice& device, const std::string& path, const bool quiet = false)
        {
            uint32_t             width = 0, height = 0;
            std::vector<uint8_t> rgba;
            if (auto read = readBmp(path, width, height, rgba); !read)
                return "hole mask: " + read.error().message;
            uint64_t holes = 0;
            for (size_t i = 0; i < rgba.size(); i += 4)
            {
                const uint8_t v = rgba[i] > 127 ? 255 : 0;
                rgba[i] = rgba[i + 1] = rgba[i + 2] = v;
                holes += v != 0 ? 1u : 0u;
            }
            vrf::Texture cpu;
            cpu.width     = width;
            cpu.height    = height;
            cpu.format    = VriFormat_RGBA8_UNORM;
            cpu.data      = std::move(rgba);
            auto uploaded = vrf::UploadTexture(device, cpu);
            if (!uploaded)
                return "hole mask: " + uploaded.error().message;
            m_SharedMask      = std::make_shared<LtcLut>();
            m_SharedMask->gpu = std::move(*uploaded);
            m_SharedMask->fg  = vrf::fg::Texture::Borrow(
                device,
                m_SharedMask->gpu.texture,
                {.extent       = {width, height},
                  .depth        = 0,
                  .format       = VriFormat_RGBA8_UNORM,
                  .numMipLevels = 1,
                  .layers       = 1,
                  .cubemap      = false,
                  .usage        = VriTextureUsage_ShaderResource},
                {VriAccess_ShaderResourceRead, VriLayout_ShaderResource, VriPipelineStage_FragmentShader});
            m_MaskMismatchLogged = false;
            if (!quiet)
                vrf::LogInfo("hole mask: {} ({}x{}, {} hole px)", path, width, height, holes);
            return {};
        }

        CameraTrack m_Track; // --camera-track; overrides the fly camera when loaded
        bool        m_HasTrack {false};
        // --flicker-csv: per-frame flicker, obtained by differencing the accumulator's running
        // totals between consecutive frames. Requires a WaitIdle per frame.
        std::ofstream           m_FlickerCsv;
        MetricsPass::FlickerRaw m_FlickerPrev;
        // --metrics-csv: per-frame scores; m_MetricFrame is the index of the frame last scored.
        std::ofstream m_MetricsCsv;
        uint32_t      m_MetricFrame {0};
        bool          m_ShowCenter {false};
        bool          m_ShowDebug {false};
        bool          m_WarnedProjectionAspect {false}; // aspect warning, logged once
        // Crop of the center panel, set in the center-warping branch of onRenderDesktop.
        glm::vec4   m_CenterCrop {0.0f, 0.0f, 1.0f, 1.0f};
        std::string m_DebugLabel {"Intermediate"};

        // Free-fly camera and the values reported by the pose copy.
        FpsCamera     m_Camera;
        float         m_FovYDegrees {60.0f};
        std::string   m_SceneProfile {"intel-sponza-tree"};
        std::string   m_AreaLightProfile {"vr"};
        vrf::Extent2D m_LastExtent {0, 0};
        vrf::Extent2D m_LoggedCenterExtent {0, 0}; // center view size, logged when it changes
        std::string   m_ProjectionFlag;
        bool          m_ShowPoseOverlay {true};
        int           m_CopyToastFrames {0};
        // Frame counter. Drives the camera track, the headset jitter and the flicker frame
        // numbering, so a headless capture is reproducible.
        uint32_t m_FrameIndex {0};
    };

    PVW_REGISTER_MODE("debug", DebugMode);
} // namespace pvw
