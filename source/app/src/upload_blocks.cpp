// Per-frame uniform blocks: camera, light, shadow and warp matrices.
#include "upload_blocks.hpp"

#include <fg/Blackboard.hpp>
#include <fg/FrameGraph.hpp>

#include <vrf/fg/upload_struct.hpp>

namespace pvw
{
    GPUCameraBlock makeCameraBlock(const vrf::Extent2D resolution, const CameraInfo& camera)
    {
        GPUCameraBlock block;
        block.projection             = camera.projection;
        block.inversedProjection     = glm::inverse(camera.projection);
        block.view                   = camera.view;
        block.inversedView           = glm::inverse(camera.view);
        block.viewProjection         = camera.projection * camera.view;
        block.inversedViewProjection = glm::inverse(block.viewProjection);
        block.resolution             = {resolution.width, resolution.height};
        block.zNear                  = camera.zNear;
        block.zFar                   = camera.zFar;
        block.fovY                   = camera.fovY;
        return block;
    }

    void uploadCameraBlock(FrameGraph&           fg,
                           FrameGraphBlackboard& blackboard,
                           const vrf::Extent2D   resolution,
                           const CameraInfo&     camera)
    {
        blackboard.add<CameraData>().cameraBlock = vrf::fg::uploadStruct(
            fg,
            "UploadCameraBlock",
            vrf::fg::TransientBuffer<GPUCameraBlock> {
                "CameraBlock", vrf::fg::BufferType::UniformBuffer, makeCameraBlock(resolution, camera)});
    }

    void uploadLightBlock(FrameGraph& fg, FrameGraphBlackboard& blackboard, const GPULightBlock& light)
    {
        blackboard.add<LightData>().lightBlock = vrf::fg::uploadStruct(
            fg,
            "UploadLightBlock",
            vrf::fg::TransientBuffer<GPULightBlock> {"LightBlock", vrf::fg::BufferType::UniformBuffer, light});
        blackboard.add<LightCpuData>().block = light;
    }

    void uploadShadowBlock(FrameGraph& fg, FrameGraphBlackboard& blackboard, const glm::mat4& lightViewProj)
    {
        blackboard.add<ShadowData>().shadowBlock = vrf::fg::uploadStruct(
            fg,
            "UploadShadowBlock",
            vrf::fg::TransientBuffer<GPUShadowBlock> {
                "ShadowBlock", vrf::fg::BufferType::UniformBuffer, GPUShadowBlock {lightViewProj}});
    }

    void uploadWarpBlock(FrameGraph&           fg,
                         FrameGraphBlackboard& blackboard,
                         const WarpInfo&       warpInfo,
                         const CameraInfo&     referenceCamera)
    {
        const glm::mat4 referenceViewProjection = referenceCamera.projection * referenceCamera.view;

        // Forward matrix F = M_B M_A^-1 and backward matrix B = M_A M_B^-1, with M_A and M_B the
        // source and target view-projection matrices (supplementary Sec. 1).
        GPUWarpBlock block;
        block.forward  = warpInfo.viewProjection * glm::inverse(referenceViewProjection);
        block.backward = referenceViewProjection * glm::inverse(warpInfo.viewProjection);

        blackboard.add<WarpUniformData>().warpMatrixBlock = vrf::fg::uploadStruct(
            fg,
            "UploadWarpBlock",
            vrf::fg::TransientBuffer<GPUWarpBlock> {"WarpBlock", vrf::fg::BufferType::UniformBuffer, block});
    }

} // namespace pvw
