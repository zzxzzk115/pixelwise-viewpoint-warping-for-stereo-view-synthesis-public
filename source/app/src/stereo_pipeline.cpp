// Stereo pipeline shared by the modes: reference rendering, warping to the target view,
// pull-push inpainting and the presentation post-process, plus the time-warp history.
#include "stereo_pipeline.hpp"
#include "asset_paths.hpp"

#include <algorithm>
#include <filesystem>
#include <format>

#include <glm/gtc/matrix_transform.hpp>

#include <vrf/asset/loaders/ktx_loader.hpp>
#include <vrf/core/log.hpp>
#include <vrf/fg/framegraph_import.hpp>
#include <vrf/fg/framegraph_texture.hpp>
#include <vrf/gpu/upload.hpp>

#include "passes/pass_profiling.hpp"
#include "passes/post_passes.hpp"

#include "stages/warps.hpp"

namespace pvw
{
    std::vector<ScenePart> SceneParts(const std::string& sceneOverride, const std::string& sceneProfile)
    {
        if (sceneProfile == "bistro")
        {
            const auto path = sceneOverride.empty() ? "assets/models/BistroOfficial/BistroExterior.fbx" : sceneOverride;
            const auto extension = std::filesystem::path(path).extension().string();
            return {{.gltfPath  = path,
                     .transform = glm::translate(glm::mat4 {1.0f}, glm::vec3 {7.0f, -1.0f, 0.0f}) *
                                  glm::scale(glm::mat4 {1.0f}, glm::vec3 {0.8f}),
                     .orcaFbx = extension == ".fbx" || extension == ".FBX"}};
        }
        if (!sceneOverride.empty())
            return {{.gltfPath = sceneOverride}};
        if (sceneProfile == "intel-sponza-study")
            return {
                {.gltfPath = "assets/models/Intel_Sponza/scene.gltf"},
                {.gltfPath  = "assets/models/Ehrengrab_Johannes_Benk/scene.gltf",
                 .transform = glm::translate(glm::mat4 {1.0f}, glm::vec3 {6.0f, 0.0f, 0.0f}) *
                              glm::rotate(glm::mat4 {1.0f}, glm::radians(90.0f), glm::vec3 {0.0f, 1.0f, 0.0f})},
            };
        return {
            {.gltfPath = "assets/models/Intel_Sponza/scene.gltf"},
            // The cypress is scaled to fit the atrium and placed on the left.
            {.gltfPath  = "assets/models/Intel_Sponza_Tree/scene.gltf",
             .transform = glm::translate(glm::mat4 {1.0f}, glm::vec3 {-5.0f, 0.0f, 0.0f}) *
                          glm::scale(glm::mat4 {1.0f}, glm::vec3 {0.65f})},
            {.gltfPath  = "assets/models/Ehrengrab_Johannes_Benk/scene.gltf",
             .transform = glm::translate(glm::mat4 {1.0f}, glm::vec3 {6.0f, 0.0f, 0.0f}) *
                          glm::rotate(glm::mat4 {1.0f}, glm::radians(90.0f), glm::vec3 {0.0f, 1.0f, 0.0f})},
        };
    }

    std::string SceneAssetKey(const std::string& sceneOverride, const std::string& sceneProfile)
    {
        return sceneProfile + '|' + sceneOverride;
    }

    bool StereoPipeline::attach(AppContext& context, const std::string& sceneOverride)
    {
        m_Reference.attach(context);
        m_Warps[static_cast<size_t>(WarpMethod::Compute)]   = std::make_unique<ComputeWarp>();
        m_Warps[static_cast<size_t>(WarpMethod::Graphics)]  = std::make_unique<GraphicsWarp>();
        m_Warps[static_cast<size_t>(WarpMethod::Iterative)] = std::make_unique<ComputeWarp>(true);
        for (const auto& warp : m_Warps)
            warp->attach(context);

        m_Inpaint.attach(context);
        m_Device        = &context.device;
        m_BlitPass      = std::make_unique<BlitPass>(context.device, context.shaders);
        m_DebugViewPass = std::make_unique<DebugViewPass>(context.device, context.shaders);

        // Loads a texture and wraps it for the frame graph. Returns the failure reason, empty on
        // success.
        const auto loadOwnedTexture = [&](const char* path, std::shared_ptr<LtcLut>& out) -> std::string {
            out                                 = std::make_shared<LtcLut>();
            vrf::GpuTexture&  gpu               = out->gpu;
            vrf::fg::Texture& framegraphTexture = out->fg;
            vrf::Texture      cpu;
            if (const auto loaded = vrf::LoadTexture(AssetPath(path), cpu); !loaded)
                return loaded.error().message;
            auto uploaded = vrf::UploadTexture(context.device, cpu);
            if (!uploaded)
                return uploaded.error().message;
            gpu               = std::move(*uploaded);
            framegraphTexture = vrf::fg::Texture::Borrow(
                context.device,
                gpu.texture,
                {.extent       = {cpu.width, cpu.height},
                 .depth        = 0,
                 .format       = cpu.format,
                 .numMipLevels = std::max(cpu.mipLevels, 1u),
                 .layers       = std::max(cpu.arrayLayers, 1u),
                 .cubemap      = cpu.isCubemap,
                 .usage        = VriTextureUsage_ShaderResource},
                {VriAccess_ShaderResourceRead, VriLayout_ShaderResource, VriPipelineStage_FragmentShader});
            return {};
        };

        if (const auto& envPath = context.renderSettings.lighting.environment.mapPath; !envPath.empty())
        {
            const std::string failure = loadOwnedTexture(envPath.c_str(), m_EnvMap);
            m_HasEnvMap               = failure.empty();
            // The sky then uses the analytic model, so that a scene still opens before its map
            // has been downloaded.
            if (!m_HasEnvMap)
            {
                m_EnvMap.reset();
                vrf::LogWarning("stereo-pipeline: cannot read environment map '{}' ({}); the sky uses the "
                                "analytic model",
                                AssetPath(envPath),
                                failure);
            }
            else
                vrf::LogInfo("stereo-pipeline: environment map '{}'", envPath);
        }

        // Scene and lookup tables are shared between modes. The key covers the scene profile and
        // the --scene path, so a different scene is loaded again.
        SharedAssets* const shared = context.sharedAssets;
        const std::string   key    = SceneAssetKey(sceneOverride, context.sceneProfile);
        if (shared && shared->holds(key))
        {
            m_Scene = shared->scene;
        }
        else
        {
            auto scene = Scene::load(context.device, SceneParts(sceneOverride, context.sceneProfile));
            if (!scene)
            {
                if (context.actions)
                    context.actions->fatal(std::format("cannot load scene: {}", scene.error().message));
                return false;
            }
            m_Scene = std::make_shared<Scene>(std::move(*scene));
            if (shared)
            {
                shared->key   = key;
                shared->scene = m_Scene;
            }
        }

        // Rectangular area lights use linearly transformed cosines (Heitz et al., "Real-Time
        // Polygonal-Light Shading with Linearly Transformed Cosines", 2016) and need two lookup
        // textures. Both are kept or neither, so shader variants never see a partial pair.
        if (shared && shared->ltcMatrix && shared->ltcMagnitude)
        {
            m_LtcMatrix    = shared->ltcMatrix;
            m_LtcMagnitude = shared->ltcMagnitude;
            m_HasLtc       = true;
            return true;
        }
        m_HasLtc = loadOwnedTexture("assets/textures/ltc_1.dds", m_LtcMatrix).empty() &&
                   loadOwnedTexture("assets/textures/ltc_2.dds", m_LtcMagnitude).empty();
        if (!m_HasLtc)
        {
            m_LtcMatrix.reset();
            m_LtcMagnitude.reset();
            vrf::LogWarning("stereo-pipeline: using four-sample rectangular-light fallback");
        }
        else
        {
            vrf::LogInfo("stereo-pipeline: loaded LTC rectangular-light lookup tables");
        }

        if (shared && m_HasLtc)
        {
            shared->ltcMatrix    = m_LtcMatrix;
            shared->ltcMagnitude = m_LtcMagnitude;
        }
        return true;
    }

    void StereoPipeline::detach(AppContext&)
    {
        // The scene and lookup tables are freed only when SharedAssets holds no other reference.
        m_HasLtc = false;
        m_LtcMatrix.reset();
        m_LtcMagnitude.reset();
        m_HasEnvMap = false;
        m_EnvMap.reset();
        m_Scene.reset();

        m_Reference.detach();
        for (auto& warp : m_Warps)
        {
            if (warp)
                warp->detach();
            warp.reset();
        }
        m_Inpaint.detach();
        m_BlitPass.reset();
        m_DebugViewPass.reset();
    }

    ReferenceStage::Ltc StereoPipeline::importLtc(FrameGraph& fg, const RenderSettings& settings)
    {
        ReferenceStage::Ltc out;
        if (m_HasLtc && settings.lighting.areaLightsEnabled)
        {
            out.matrix    = vrf::fg::importTexture(fg, "LtcMatrix", &m_LtcMatrix->fg);
            out.magnitude = vrf::fg::importTexture(fg, "LtcMagnitude", &m_LtcMagnitude->fg);
            out.valid     = true;
        }
        if (m_HasEnvMap && settings.lighting.environment.enabled)
        {
            out.envMap    = vrf::fg::importTexture(fg, "EnvironmentMap", &m_EnvMap->fg);
            out.hasEnvMap = true;
        }
        return out;
    }

    StereoPipeline::View StereoPipeline::renderReference(FrameGraph&           fg,
                                                         FrameGraphBlackboard& blackboard,
                                                         const CameraInfo&     camera,
                                                         const vrf::Extent2D   extent,
                                                         const RenderSettings& settings,
                                                         const uint64_t        graphSerial)
    {
        return m_Reference.addPasses(
            fg, blackboard, *m_Scene, camera, extent, settings, importLtc(fg, settings), graphSerial);
    }

    FrameGraphResource StereoPipeline::warpInpaint(FrameGraph&           fg,
                                                   FrameGraphBlackboard& blackboard,
                                                   const View&           reference,
                                                   const glm::mat4&      targetView,
                                                   const glm::mat4&      targetProjection,
                                                   const CameraInfo&     referenceCamera,
                                                   const vrf::Extent2D   extent,
                                                   const RenderSettings& settings,
                                                   WarpDebug* const      debug)
    {
        if (debug)
            *debug = {};

        const WarpContext warpCtx {.fg               = fg,
                                   .blackboard       = blackboard,
                                   .reference        = reference,
                                   .settings         = settings,
                                   .referenceCamera  = referenceCamera,
                                   .targetView       = targetView,
                                   .targetProjection = targetProjection,
                                   .extent           = extent,
                                   .debug            = debug};
        const auto        warp = selectWarp(settings).addPasses(warpCtx);
        return inpaintAndPresent(fg, warp.warped, warp.computeWarping, reference, extent, settings, debug);
    }

    StereoPipeline::EyePair StereoPipeline::warpInpaintEyes(FrameGraph&           fg,
                                                            FrameGraphBlackboard& blackboard,
                                                            const View&           reference,
                                                            const glm::mat4&      leftView,
                                                            const glm::mat4&      leftProjection,
                                                            const glm::mat4&      rightView,
                                                            const glm::mat4&      rightProjection,
                                                            const CameraInfo&     referenceCamera,
                                                            const vrf::Extent2D   extent,
                                                            const RenderSettings& settings,
                                                            WarpDebug* const      debug)
    {
        if (debug)
            *debug = {};

        // Center warping: two independent warps from the same source view. The debug outputs
        // follow one eye.
        WarpDebug* const  leftDebug    = settings.debug.centerLeftEye ? debug : nullptr;
        WarpDebug* const  rightDebug   = settings.debug.centerLeftEye ? nullptr : debug;
        auto&             warpStrategy = selectWarp(settings);
        const WarpContext leftCtx {.fg               = fg,
                                   .blackboard       = blackboard,
                                   .reference        = reference,
                                   .settings         = settings,
                                   .referenceCamera  = referenceCamera,
                                   .targetView       = leftView,
                                   .targetProjection = leftProjection,
                                   .extent           = extent,
                                   .debug            = leftDebug};
        const WarpContext rightCtx {.fg               = fg,
                                    .blackboard       = blackboard,
                                    .reference        = reference,
                                    .settings         = settings,
                                    .referenceCamera  = referenceCamera,
                                    .targetView       = rightView,
                                    .targetProjection = rightProjection,
                                    .extent           = extent,
                                    .debug            = rightDebug};
        const auto        warpLeft  = warpStrategy.addPasses(leftCtx);
        const auto        warpRight = warpStrategy.addPasses(rightCtx);
        return {.left = inpaintAndPresent(
                    fg, warpLeft.warped, warpRight.computeWarping, reference, extent, settings, leftDebug),
                .right = inpaintAndPresent(
                    fg, warpRight.warped, warpRight.computeWarping, reference, extent, settings, rightDebug)};
    }

    IWarp& StereoPipeline::selectWarp(const RenderSettings& settings) const { return warpFor(settings.warp.method); }

    FrameGraphResource StereoPipeline::inpaintAndPresent(FrameGraph&              fg,
                                                         const FrameGraphResource warped,
                                                         const bool               computeWarping,
                                                         const View&              reference,
                                                         const vrf::Extent2D      extent,
                                                         const RenderSettings&    settings,
                                                         WarpDebug* const         debug)
    {
        const FrameGraphResource filled = m_Inpaint.addPasses(
            {.fg = fg, .settings = settings, .warped = warped, .computeWarping = computeWarping, .debug = debug});

        return m_Reference.postProcess().addPass(fg,
                                                 reference.cameraBlock,
                                                 filled,
                                                 reference.depth,
                                                 reference.normal,
                                                 reference.metallicRoughnessAO,
                                                 extent,
                                                 {.fxaa = settings.post.fxaa});
    }

    void StereoPipeline::storeTimeWarpHistory(FrameGraph&       fg,
                                              const View&       reference,
                                              const CameraInfo& camera,
                                              const uint32_t    eye)
    {
        auto& slot = m_TimeWarp[eye & 1u];
        // The stored color is reference.color, the warp source, not displayColor.
        mirrorToPersistent(fg, reference.color, slot.color, vrf::fg::ImageAspect::Color);
        mirrorToPersistent(fg, reference.depth, slot.depth, vrf::fg::ImageAspect::Depth);
        slot.camera = camera;
        slot.valid  = static_cast<bool>(slot.color) && static_cast<bool>(slot.depth);
    }

    bool StereoPipeline::hasTimeWarpHistory(const uint32_t eye) const { return m_TimeWarp[eye & 1u].valid; }

    const CameraInfo& StereoPipeline::timeWarpCamera(const uint32_t eye) const { return m_TimeWarp[eye & 1u].camera; }

    void StereoPipeline::discardTimeWarpHistory()
    {
        for (auto& slot : m_TimeWarp)
            slot.valid = false;
    }

    StereoPipeline::View StereoPipeline::importTimeWarpSource(FrameGraph&           fg,
                                                              FrameGraphBlackboard& blackboard,
                                                              const uint32_t        eye,
                                                              const vrf::Extent2D   extent)
    {
        auto& slot = m_TimeWarp[eye & 1u];
        if (!m_TimeWarpVisibilityStub)
        {
            auto created =
                vrf::fg::Texture::Create(*m_Device,
                                         {.extent = {1, 1},
                                          .format = VriFormat_R32_UINT,
                                          .usage  = VriTextureUsage_ShaderResource | VriTextureUsage_TransferDst});
            if (created)
                m_TimeWarpVisibilityStub = std::move(*created);
            else
                vrf::LogError("stereo-pipeline: time-warp visibility stub: {}", created.error().message);
        }

        View view;
        view.color        = vrf::fg::importTexture(fg, "TimeWarpPrevColor", &slot.color);
        view.depth        = vrf::fg::importTexture(fg, "TimeWarpPrevDepth", &slot.depth);
        view.displayColor = view.color;
        // The remaining inputs are bound but not sampled when warping from the stored frame.
        view.sourceVisibility    = vrf::fg::importTexture(fg, "TimeWarpVisibilityStub", &m_TimeWarpVisibilityStub);
        view.normal              = view.color;
        view.metallicRoughnessAO = view.color;
        // Camera of the stored frame, which is the source view. The warp matrices are uploaded
        // by the warp strategy from WarpContext::referenceCamera; this block is bound by the
        // presentation post-process.
        uploadCameraBlock(fg, blackboard, extent, slot.camera);
        view.cameraBlock = blackboard.get<CameraData>().cameraBlock;
        return view;
    }

    void StereoPipeline::mirrorToPersistent(FrameGraph&              fg,
                                            const FrameGraphResource src,
                                            vrf::fg::Texture&        dstSurface,
                                            vrf::fg::ImageAspect     aspect)
    {
        // (Re)create the destination to match the source.
        const auto desc = fg.getDescriptor<vrf::fg::FrameGraphTexture>(src);
        if (!dstSurface || dstSurface.GetDesc().extent.width != desc.extent.width ||
            dstSurface.GetDesc().extent.height != desc.extent.height || dstSurface.GetDesc().format != desc.format)
        {
            auto created =
                vrf::fg::Texture::Create(*m_Device,
                                         {.extent = desc.extent,
                                          .format = desc.format,
                                          .usage  = VriTextureUsage_ShaderResource | VriTextureUsage_TransferDst});
            if (created)
                dstSurface = std::move(*created);
            else
            {
                vrf::LogError("stereo-pipeline: time-warp history surface: {}", created.error().message);
                return;
            }
        }

        struct MirrorData
        {
            FrameGraphResource src {-1};
        };
        // The destination is imported and declared as a write of this pass. An imported write
        // counts as a side effect, which keeps the pass and its read of the source alive through
        // the frame graph's culling and lifetime tracking.
        const auto dstId = vrf::fg::importTexture(fg, "MirrorDst", &dstSurface);
        addProfiledPass<MirrorData>(
            fg,
            "TimeWarpStore",
            [&](FrameGraph::Builder& builder, MirrorData& data) {
                // Transfer-stage declarations: the frame graph transitions the source to
                // CopySource and the destination to CopyDestination.
                data.src = src;
                builder.read(src,
                             vrf::fg::TextureRead {
                                 .binding     = {.location      = {.set = 0, .binding = 0},
                                                 .pipelineStage = vrf::fg::PipelineStage::Transfer},
                                 .type        = vrf::fg::TextureRead::Type::SampledImage,
                                 .imageAspect = aspect,
                             });
                (void)builder.write(dstId,
                                    vrf::fg::ImageWrite {
                                        .binding     = {.location      = {.set = 0, .binding = 1},
                                                        .pipelineStage = vrf::fg::PipelineStage::Transfer},
                                        .imageAspect = aspect,
                                    });
            },
            [this, &dstSurface, aspect](const MirrorData& data, FrameGraphPassResources& resources, void* ctx) {
                auto& rc  = *static_cast<vrf::fg::RenderContext*>(ctx);
                auto* src = resources.get<vrf::fg::FrameGraphTexture>(data.src).texture;
                auto& dst = dstSurface;
                if (!src || !dst)
                    return;
                VriTextureRegionDesc region {}; // mip 0, offset 0, width/height 0 = full extent
                region.layerNum = 1;
                region.aspect   = aspect == vrf::fg::ImageAspect::Depth ? VriImageAspect_Depth : VriImageAspect_Color;
                const VriTextureCopyDesc copy {.src = region, .dst = region};
                rc.device.Core().CmdCopyTexture(rc.cmd, dst.Handle(), src->Handle(), &copy);
                // Both textures return to a sampleable state for the following passes.
                rc.TransitionTexture(
                    *src, {VriAccess_ShaderResourceRead, VriLayout_ShaderResource, VriPipelineStage_ComputeShader});
                rc.TransitionTexture(
                    dst, {VriAccess_ShaderResourceRead, VriLayout_ShaderResource, VriPipelineStage_ComputeShader});
                rc.resourceSet.clear();
            });
    }
} // namespace pvw
