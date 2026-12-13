/*
 * CPU mirrors of the GPU constant blocks (camera, light, shadow, warp) and the framegraph passes
 * that upload them. The layouts must match the shader-side declarations named at each struct.
 */
#pragma once

#include <fg/FrameGraphResource.hpp>
#include <fg/Fwd.hpp>
#include <glm/glm.hpp>

#include <vrf/core/math.hpp>

namespace pvw
{
    // ---- blackboard entries ----
    struct CameraData
    {
        FrameGraphResource cameraBlock;
    };
    struct LightData
    {
        FrameGraphResource lightBlock;
    };
    struct ShadowData
    {
        FrameGraphResource shadowBlock; // light-space view-projection for the shadow pass
    };
    struct GBufferData
    {
        FrameGraphResource albedo;
        FrameGraphResource normal;
        FrameGraphResource emissive;
        FrameGraphResource metallicRoughnessAO;
        FrameGraphResource coatSpec;   // OpenPBR specular/coat params
        FrameGraphResource visibility; // geometryIndex + 1; zero is sky/miss
        FrameGraphResource depth;
    };
    struct SceneColorData
    {
        FrameGraphResource hdr;
    };

    // ---- CPU-side camera description ----
    struct CameraInfo
    {
        glm::mat4 projection {1.0f};
        glm::mat4 view {1.0f};
        float     zNear {0.1f};
        float     zFar {1000.0f};
        float     fovY {60.0f}; // degrees
    };

    // ---- GPU block layouts (std140-compatible) ----
    // Matches CameraBlock in camera.slang.
    struct GPUCameraBlock
    {
        glm::mat4  projection;
        glm::mat4  inversedProjection;
        glm::mat4  view;
        glm::mat4  inversedView;
        glm::mat4  viewProjection;
        glm::mat4  inversedViewProjection;
        glm::uvec2 resolution;
        glm::uvec2 padding0 {};
        float      zNear;
        float      zFar;
        float      fovY;
        float      padding1 {};
        glm::vec4  frustumPlanes[6] {};
    };

    // Matches ShadowBlock in shadow.slang: the directional light's view-projection.
    struct GPUShadowBlock
    {
        glm::mat4 lightViewProj {1.0f};
    };

    constexpr int kMaxPointLights = 128;
    constexpr int kMaxAreaLights  = 32;

    struct GPULightBlock
    {
        // Matches LightBlock in lights.slang. The leading flags occupy one ivec4:
        //   x = useDirectionalLight, y = reserved, z = shadowsEnabled, w = reserved.
        alignas(16) glm::ivec4 useDirectionalLight {1, 0, 1, 0};
        struct GPUDirectionalLight
        {
            glm::vec3 direction {0.0f, -1.0f, 0.0f};
            float     shadowBias {0.002f};
            glm::vec3 color {1.0f};
            float     intensity {2.0f};
            glm::mat4 lightSpaceMatrix {1.0f};
        } directionalLight;
        alignas(16) glm::ivec4 pointLightCount {0, 0, 0, 0};
        struct GPUPointLight
        {
            glm::vec4 posIntensity;
            glm::vec4 colorRadius;
        } pointLights[kMaxPointLights] {};
        alignas(16) glm::ivec4 areaLightCount {0, 0, 0, 0};
        struct GPUAreaLight
        {
            glm::vec4 posIntensity;
            glm::vec4 uTwoSided;
            glm::vec4 vPadding;
            glm::vec4 color;
        } areaLights[kMaxAreaLights] {};
        alignas(16) glm::vec4 skyParams {0.0f, 1.0f, 0.9999f, 0.0f};
        alignas(16) glm::vec4 skyZenith {0.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) glm::vec4 skyHorizon {0.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) glm::vec4 skyGround {0.0f, 0.0f, 0.0f, 0.0f};
    };

    // CPU copy of the frame's light block, stored on the blackboard next to the upload.
    struct LightCpuData
    {
        GPULightBlock block {};
    };

    // ---- warp block: target view, and the forward and backward reprojection matrices ----
    struct WarpInfo
    {
        glm::mat4 view {1.0f};
        glm::mat4 viewProjection {1.0f};
    };

    struct WarpUniformData
    {
        FrameGraphResource warpMatrixBlock;
    };

    // Matches WarpBlock in the warp shaders. forward = M_B * M_A^-1 maps source NDC to target
    // NDC, backward = M_A * M_B^-1 the reverse (supplement Sec. 1).
    struct GPUWarpBlock
    {
        glm::mat4 forward {1.0f};
        glm::mat4 backward {1.0f};
    };

    // ---- upload helpers: each adds an upload pass and fills the blackboard ----
    void uploadCameraBlock(FrameGraph&, FrameGraphBlackboard&, vrf::Extent2D resolution, const CameraInfo&);
    void uploadLightBlock(FrameGraph&, FrameGraphBlackboard&, const GPULightBlock&);
    void uploadShadowBlock(FrameGraph&, FrameGraphBlackboard&, const glm::mat4& lightViewProj);
    void uploadWarpBlock(FrameGraph&, FrameGraphBlackboard&, const WarpInfo&, const CameraInfo& referenceCamera);

    [[nodiscard]] GPUCameraBlock makeCameraBlock(vrf::Extent2D resolution, const CameraInfo&);
} // namespace pvw
