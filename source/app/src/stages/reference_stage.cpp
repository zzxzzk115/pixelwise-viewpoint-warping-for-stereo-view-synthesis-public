// Rendering of the reference (source) view: shadow map, G-buffer, HBAO, deferred lighting and
// post-processing. The result provides the colour, depth and geometry identifiers that the warp
// reads.

#include "stages/reference_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/trigonometric.hpp>

#include "frustum.hpp"
#include "scene.hpp"

namespace pvw
{
    namespace
    {
        // Packs the lighting settings into the GPU light block. The caller fills in the shadow
        // matrix and the shadow flag.
        [[nodiscard]] GPULightBlock makeLightBlock(const RenderSettings& settings)
        {
            const auto&   lighting = settings.lighting;
            GPULightBlock light;
            light.directionalLight.direction  = glm::normalize(lighting.direction);
            light.directionalLight.shadowBias = std::max(settings.shadow.depthBias, 0.0f);
            light.directionalLight.color      = lighting.color;
            light.directionalLight.intensity  = lighting.intensity;

            if (lighting.pointLightsEnabled)
            {
                const uint32_t count =
                    std::min<uint32_t>(static_cast<uint32_t>(lighting.pointLights.size()), kMaxPointLights);
                light.pointLightCount.x = static_cast<int>(count);
                for (uint32_t i = 0; i < count; ++i)
                {
                    const auto& src                   = lighting.pointLights[i];
                    light.pointLights[i].posIntensity = glm::vec4 {src.position, src.intensity};
                    light.pointLights[i].colorRadius  = glm::vec4 {src.color, src.radius};
                }
            }
            if (lighting.areaLightsEnabled)
            {
                const uint32_t count =
                    std::min<uint32_t>(static_cast<uint32_t>(lighting.areaLights.size()), kMaxAreaLights);
                light.areaLightCount.x = static_cast<int>(count);
                for (uint32_t i = 0; i < count; ++i)
                {
                    const auto&     src = lighting.areaLights[i];
                    const glm::mat4 rotation =
                        glm::rotate(glm::mat4 {1.0f}, src.rotZ * glm::two_pi<float>(), glm::vec3 {0, 0, 1}) *
                        glm::rotate(glm::mat4 {1.0f}, src.rotY * glm::two_pi<float>(), glm::vec3 {0, 1, 0});
                    const glm::vec3 u = glm::vec3 {rotation * glm::vec4 {1, 0, 0, 0}} * (src.width * 0.5f);
                    const glm::vec3 v = glm::vec3 {rotation * glm::vec4 {0, 1, 0, 0}} * (src.height * 0.5f);
                    // u and v are the half-extent vectors of the rectangle. uTwoSided.w is 1 for a
                    // two-sided light, vPadding.w is 1 when the emitter itself is not drawn.
                    light.areaLights[i].posIntensity = glm::vec4 {src.position, src.intensity};
                    light.areaLights[i].uTwoSided    = glm::vec4 {u, src.twoSided ? 1.0f : 0.0f};
                    light.areaLights[i].vPadding     = glm::vec4 {v, src.visible ? 0.0f : 1.0f};
                    light.areaLights[i].color        = glm::vec4 {src.color, 0.0f};
                }
            }
            // areaLightCount.y holds the bit pattern of the float emitter radiance scale.
            std::memcpy(&light.areaLightCount.y, &lighting.emitterRadianceScale, sizeof(float));
            // skyParams: x = 0 without sky, 1 with a sky and no environment map, 2 with an
            // environment map; y = intensity; z = cosine of the sun's angular radius; w = sun
            // radiance.
            const auto& env = lighting.environment;
            light.skyParams = glm::vec4 {env.enabled ? (env.mapPath.empty() ? 1.0f : 2.0f) : 0.0f,
                                         env.intensity,
                                         std::cos(glm::radians(std::max(env.sunAngularRadiusDeg, 0.0f))),
                                         env.sunRadiance};
            light.skyZenith  = glm::vec4 {env.zenith, 0.0f};
            light.skyHorizon = glm::vec4 {env.horizon, 0.0f};
            light.skyGround  = glm::vec4 {env.ground, 0.0f};
            return light;
        }

        // View-projection of the directional shadow camera. Clip space is Y-up with depth in [0,
        // 1], hence the RH_ZO projection without a Y flip.
        [[nodiscard]] glm::mat4 makeLightSpace(const RenderSettings& settings)
        {
            const auto&     shadow = settings.shadow;
            const glm::vec3 dir    = glm::normalize(settings.lighting.direction);
            const glm::vec3 up     = glm::abs(dir.y) > 0.999f ? glm::vec3 {0, 0, 1} : glm::vec3 {0, 1, 0};
            const glm::mat4 view   = glm::lookAt(-dir * shadow.lightDistance, glm::vec3 {0.0f}, up);
            const glm::mat4 proj   = glm::orthoRH_ZO(
                shadow.left, shadow.right, shadow.bottom, shadow.top, shadow.lightNear, shadow.lightFar);
            return proj * view;
        }
    } // namespace

    void ReferenceStage::attach(AppContext& context)
    {
        m_GBufferPass     = std::make_unique<GBufferPass>(context.device, context.shaders);
        m_ShadowPass      = std::make_unique<ShadowPass>(context.device, context.shaders);
        m_LightingPass    = std::make_unique<DeferredLightingPass>(context.device, context.shaders);
        m_HbaoPass        = std::make_unique<HbaoPass>(context.device, context.shaders);
        m_PostProcessPass = std::make_unique<PostProcessPass>(context.device, context.shaders);
    }

    void ReferenceStage::detach()
    {
        m_GBufferPass.reset();
        m_ShadowPass.reset();
        m_LightingPass.reset();
        m_HbaoPass.reset();
        m_PostProcessPass.reset();
    }

    ReferenceView ReferenceStage::addPasses(FrameGraph&           fg,
                                            FrameGraphBlackboard& blackboard,
                                            Scene&                scene,
                                            const CameraInfo&     camera,
                                            const vrf::Extent2D   extent,
                                            const RenderSettings& settings,
                                            const Ltc&            ltc,
                                            const uint64_t        graphSerial)
    {
        uploadCameraBlock(fg, blackboard, extent, camera);
        GPULightBlock light = makeLightBlock(settings);

        scene.setTransform(glm::mat4 {1.0f});

        // The G-buffer pass culls draws against the camera frustum.
        const Frustum cameraFrustum {camera.projection * camera.view};

        const DrawFilter cameraFilter {.cull = &cameraFrustum};

        FrameGraphResource shadowMap;
        if (settings.lighting.shadows)
        {
            const glm::mat4 lightSpace              = makeLightSpace(settings);
            light.directionalLight.lightSpaceMatrix = lightSpace;
            light.useDirectionalLight.z             = 1; // shadowsEnabled
            uploadLightBlock(fg, blackboard, light);
            uploadShadowBlock(fg, blackboard, lightSpace);

            m_GBufferPass->addPass(fg, blackboard, scene, extent, cameraFilter);
            const uint32_t mapSize = std::clamp(settings.shadow.mapSize, 256u, 16384u);
            // The shadow pass culls against the light frustum: a caster outside the camera view can
            // still cast a shadow into it.
            const Frustum lightFrustum {lightSpace};
            shadowMap = m_ShadowPass->addPass(
                fg, blackboard, scene, {mapSize, mapSize}, lightSpace, graphSerial, true, {.cull = &lightFrustum});
        }
        else
        {
            // Shadows disabled: a cleared 1x1 map keeps the comparison-sampled binding valid. The
            // shadowsEnabled flag makes the shader skip the lookup, so the matrix is unused.
            light.directionalLight.lightSpaceMatrix = glm::mat4 {1.0f};
            light.useDirectionalLight.z             = 0; // shadowsEnabled
            uploadLightBlock(fg, blackboard, light);
            uploadShadowBlock(fg, blackboard, glm::mat4 {1.0f});

            m_GBufferPass->addPass(fg, blackboard, scene, extent, cameraFilter);
            shadowMap = m_ShadowPass->addPass(fg, blackboard, scene, {1, 1}, glm::mat4 {1.0f}, graphSerial, false);
        }

        const auto& gbuffer = blackboard.get<GBufferData>();

        // Geometry identifiers of the source view come from the G-buffer (R32_UINT, 0 = sky). The
        // backward pass uses them for sky lookup and, with --vb-warp, for colour filtering and
        // outlier correction.
        const FrameGraphResource sourceVisibility = gbuffer.visibility;

        const bool enableLtc = ltc.valid;

        FrameGraphResource hbao {-1};
        if (settings.post.hbao)
        {
            hbao = m_HbaoPass->addPass(fg,
                                       blackboard.get<CameraData>().cameraBlock,
                                       gbuffer.depth,
                                       gbuffer.normal,
                                       extent,
                                       {.radius          = settings.post.hbaoRadius,
                                        .bias            = settings.post.hbaoBias,
                                        .intensity       = settings.post.hbaoIntensity,
                                        .maxRadiusPixels = settings.post.hbaoMaxRadiusPixels,
                                        .stepCount       = settings.post.hbaoStepCount,
                                        .directionCount  = settings.post.hbaoDirectionCount});
        }

        const bool enableEnvMap = ltc.hasEnvMap && settings.lighting.environment.enabled;
        m_LightingPass->addPass(fg,
                                blackboard,
                                shadowMap,
                                hbao,
                                settings.post.hbao,
                                ltc.matrix,
                                ltc.magnitude,
                                enableLtc,
                                ltc.envMap,
                                enableEnvMap,
                                extent);

        // Two post passes. The first applies SSR and tone mapping and produces the image the warp
        // samples. The second adds FXAA and produces the image displayed for the reference view.
        // The warp does not sample antialiased colour.
        const auto postColor =
            m_PostProcessPass->addPass(fg,
                                       blackboard.get<CameraData>().cameraBlock,
                                       blackboard.get<SceneColorData>().hdr,
                                       gbuffer.depth,
                                       gbuffer.normal,
                                       gbuffer.metallicRoughnessAO,
                                       extent,
                                       {.ssr              = settings.post.ssr,
                                        .toneMapping      = settings.post.toneMapping,
                                        .toneMapOperator  = static_cast<uint32_t>(settings.post.toneMapOperator),
                                        .fxaa             = false,
                                        .reflectionFactor = settings.post.ssrReflectionFactor,
                                        .maxSteps         = settings.post.ssrMaxSteps,
                                        .binaryRefinement = settings.post.ssrBinaryRefinement,
                                        .stride           = settings.post.ssrStride,
                                        .thickness        = settings.post.ssrThickness});
        const auto displayColor = m_PostProcessPass->addPass(fg,
                                                             blackboard.get<CameraData>().cameraBlock,
                                                             postColor,
                                                             gbuffer.depth,
                                                             gbuffer.normal,
                                                             gbuffer.metallicRoughnessAO,
                                                             extent,
                                                             {.fxaa = settings.post.fxaa});

        return {
            .color               = postColor,
            .displayColor        = displayColor,
            .depth               = gbuffer.depth,
            .normal              = gbuffer.normal,
            .metallicRoughnessAO = gbuffer.metallicRoughnessAO,
            .sourceVisibility    = sourceVisibility,
            .cameraBlock         = blackboard.get<CameraData>().cameraBlock,
        };
    }
} // namespace pvw
