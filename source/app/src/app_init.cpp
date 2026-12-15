// Application setup and teardown: window, device, swapchain, samplers, shader library, ImGui and
// the VR driver, plus the swapchain backbuffers and the present mode.
#include "app.hpp"
#include "asset_paths.hpp"

#include <cstdio>

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif
#include <vrf/core/log.hpp>

#include "gui/app_windows.hpp"
#include "headset_profiles.hpp"

namespace pvw
{
    App::~App() { shutdown(); }

    bool App::init()
    {
        // ---- 1. probe OpenXR before creating the device --------------------
        // The probe runs unless --sim is given, whatever the startup mode: xrCreateInstance must
        // precede device creation (XR_KHR_vulkan_enable2 interposes it; on macOS XR_KHR_metal_enable
        // names the Metal device), so a run that did not probe cannot enter VR after a later switch
        // to vr mode.
        m_XrProbed = !m_Options.forceSim;
#if defined(__APPLE__)
        constexpr bool kMetal = true;
#else
        constexpr bool kMetal = false;
#endif
        m_Vr = vrf::xr::VrDriver::Probe(
            {.applicationName = "pixelwise-viewpoint-warping", .enableXr = m_XrProbed, .metal = kMetal});

        // ---- 2. window (none with --headless) ----------------------------------
        if (!m_Options.headless)
        {
            vrf::WindowDesc windowDesc;
            windowDesc.title  = "Pixel-wise Viewpoint Warping (pvw)";
            windowDesc.extent = {1600, 900};
            auto windowResult = vrf::Window::Create(windowDesc);
            if (!windowResult)
            {
                std::fprintf(stderr, "[pvw] window: %s\n", windowResult.error().message.c_str());
                return false;
            }
            m_Window = std::move(*windowResult);
        }

        // ---- 3. device (XR-compatible when a runtime was probed) -------------
        vrf::RenderDeviceDesc deviceDesc;
#if defined(__APPLE__)
        deviceDesc.api = vrf::GraphicsApi::Metal;
#else
        deviceDesc.api = vrf::GraphicsApi::Vulkan;
#endif
#if defined(NDEBUG)
        deviceDesc.validation = false;
#else
        deviceDesc.validation = true;
#endif
        // XR interposes Vulkan device creation or names the Metal device; null when no runtime was
        // probed.
        deviceDesc.nativeCreateInfo = m_Vr.DeviceCreateHooks();
        auto deviceResult           = vrf::RenderDevice::Create(deviceDesc);
        if (!deviceResult)
        {
            std::fprintf(stderr, "[pvw] device: %s\n", deviceResult.error().message.c_str());
            return false;
        }
        m_Device = std::move(*deviceResult);
        vrf::LogInfo("[pvw] device: api={}", deviceDesc.api == vrf::GraphicsApi::Metal ? "Metal" : "Vulkan");

        // ---- 4. presentation + frame services ---------------------------------
        if (!m_Options.headless)
        {
            vrf::SwapchainDesc swapDesc;
            swapDesc.window = m_Window->Handle();
            swapDesc.extent = m_Window->Extent();
            // --no-vsync applies to the first swapchain, so no rebuild is needed on the first frame.
            swapDesc.presentMode = m_RenderSettings.presentation.vsync ? VriPresentMode_Fifo : VriPresentMode_Immediate;
            auto swapResult      = vrf::Swapchain::Create(m_Device, swapDesc);
            if (!swapResult)
            {
                std::fprintf(stderr, "[pvw] swapchain: %s\n", swapResult.error().message.c_str());
                return false;
            }
            m_Swapchain = std::move(*swapResult);
        }

        auto framesResult = vrf::FrameStream::Create(m_Device, kFramesInFlight);
        if (!framesResult)
        {
            std::fprintf(stderr, "[pvw] frame stream: %s\n", framesResult.error().message.c_str());
            return false;
        }
        m_Frames = std::move(*framesResult);

        // GPU timing is disabled but valid on backends without timestamp queries.
        if (auto prof = vrf::GpuProfiler::Create(m_Device, m_Frames.FramesInFlight()))
            m_GpuProfiler = std::move(*prof);
        else
            std::fprintf(stderr, "[pvw] gpu profiler: %s\n", prof.error().message.c_str());
        vrf::LogInfo("[pvw] gpu timing: {}", m_GpuProfiler.Enabled() ? "enabled" : "unsupported on this device");

        for (uint32_t i = 0; i < kFramesInFlight; ++i)
        {
            m_DescriptorAllocators.emplace_back(m_Device);
        }
        m_TransientResources = std::make_unique<vrf::fg::TransientResources>(m_Device, kFramesInFlight);
        m_SamplerCache       = vrf::SamplerCache {m_Device};

        rebuildBackbuffers();

        // ---- 5. common samplers (name -> descriptor, as the passes expect) ----
        {
            VriSamplerDesc linear {};
            linear.magFilter          = VriFilter_Linear;
            linear.minFilter          = VriFilter_Linear;
            linear.mipmapMode         = VriMipmapMode_Linear;
            linear.addressModeU       = VriAddressMode_ClampToEdge;
            linear.addressModeV       = VriAddressMode_ClampToEdge;
            linear.addressModeW       = VriAddressMode_ClampToEdge;
            m_Samplers["linearClamp"] = m_SamplerCache.Get(linear);

            VriSamplerDesc nearest {};
            nearest.magFilter          = VriFilter_Nearest;
            nearest.minFilter          = VriFilter_Nearest;
            nearest.mipmapMode         = VriMipmapMode_Nearest;
            nearest.addressModeU       = VriAddressMode_ClampToEdge;
            nearest.addressModeV       = VriAddressMode_ClampToEdge;
            nearest.addressModeW       = VriAddressMode_ClampToEdge;
            m_Samplers["nearestClamp"] = m_SamplerCache.Get(nearest);

            // Shadow maps are depth textures, sampled with SampleCmpLevelZero through a
            // LessOrEqual comparison sampler.
            VriSamplerDesc shadowCompare {};
            shadowCompare.magFilter  = VriFilter_Linear;
            shadowCompare.minFilter  = VriFilter_Linear;
            shadowCompare.mipmapMode = VriMipmapMode_Nearest;
            // Outside the light frustum there is no occluder, so a depth border of 1 compares as
            // visible. The shader also guards each PCF tap for backends that emulate
            // ClampToBorder with ClampToEdge.
            shadowCompare.addressModeU  = VriAddressMode_ClampToBorder;
            shadowCompare.addressModeV  = VriAddressMode_ClampToBorder;
            shadowCompare.addressModeW  = VriAddressMode_ClampToBorder;
            shadowCompare.borderColor   = VriBorderColor_FloatOpaqueWhite;
            shadowCompare.compareEnable = VRI_TRUE;
            shadowCompare.compareOp     = VriCompareOp_LessOrEqual;
            shadowCompare.maxLod        = 1.0f;
            m_Samplers["shadowCompare"] = m_SamplerCache.Get(shadowCompare);

            VriSamplerDesc anisotropic {};
            anisotropic.magFilter    = VriFilter_Linear;
            anisotropic.minFilter    = VriFilter_Linear;
            anisotropic.mipmapMode   = VriMipmapMode_Linear;
            anisotropic.addressModeU = VriAddressMode_Repeat;
            anisotropic.addressModeV = VriAddressMode_Repeat;
            anisotropic.addressModeW = VriAddressMode_Repeat;
            // No anisotropy is requested; the sampler is trilinear.
            anisotropic.maxLod              = 16.0f;
            m_Samplers["anisotropicRepeat"] = m_SamplerCache.Get(anisotropic);
        }

        // ---- 6. shader library (cooked from assets/shaders/slang) ---------------
        m_Shaders.loadDomains({ShaderLibraryPath()});
        if (m_Shaders.empty())
        {
            std::fprintf(stderr, "[pvw] warning: assets/shaders/pvw.vshlib missing - scene passes disabled\n");
        }

        // ---- 7. ImGui (none with --headless) ---------------------------------------
#if defined(VRF_WITH_IMGUI)
        if (!m_Options.headless)
        {
            IMGUI_CHECKVERSION();
            ImGui::CreateContext();
            ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable; // dockable, non-modal tool windows
            // Multi-viewport support lets a tool panel be dragged out of the main window. The
            // renderer side is registered below, once the ImGui backends exist.
            ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
            vrf::ui::ApplyTheme(m_Theme);
            m_Window->InitImGui();

            ImGuiIO&       io     = ImGui::GetIO();
            unsigned char* pixels = nullptr;
            int            width = 0, height = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

            for (auto& backend : m_ImGui)
            {
                auto imguiResult = vrf::ImGuiBackend::Create(m_Device,
                                                             m_Swapchain.Format(),
                                                             VriFormat_Unknown,
                                                             pixels,
                                                             static_cast<uint32_t>(width),
                                                             static_cast<uint32_t>(height));
                if (!imguiResult)
                {
                    std::fprintf(stderr, "[pvw] imgui: %s\n", imguiResult.error().message.c_str());
                    return false;
                }
                backend = std::move(*imguiResult);
            }
            io.Fonts->SetTexID(reinterpret_cast<ImTextureID>(m_ImGui.front().FontView()));
            // The first backend, whose font atlas ImGui uses, also renders the detached windows.
            if (auto viewports = m_ImGui.front().EnableViewports(m_Window->Backend(), m_Swapchain.Format()); !viewports)
            {
                vrf::LogWarning("imgui viewports unavailable: {}", viewports.error().message);
                ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_ViewportsEnable;
            }
        }

        // ---- 7b. dockable tool windows --------------------------------------------
        if (!m_Options.headless)
        {
            m_UiWindows.add<ControlsWindow>(*this);
            m_UiWindows.add<StatsWindow>(*this);
            m_UiWindows.add<SettingsWindow>();
            m_UiWindows.add<ProfilerWindow>(m_ProfilerPanel);
            m_UiWindows.add<ResourceWindow>(m_ResourcePanel);
            m_ViewportWindow = &m_UiWindows.add<ViewportWindow>(
                [this]() -> ViewportContent { return m_Mode ? m_Mode->viewportContent() : ViewportContent {}; });
        }
#endif

        // ---- 8. VR driver: bind services and create the simulator rig ---------------
        {
            if (m_Options.headsetProfile >= 0)
                m_ResolutionProfile = m_Options.headsetProfile;
            // Per-eye extent of the simulator rig: the resolution profile, the window size for
            // "Match viewport" ({0,0}), or an explicit --render-width and --render-height.
            vrf::xr::SimStereoRigDesc rigDesc;
            rigDesc.eyeExtent = kHeadsetProfiles[m_ResolutionProfile].perEye;
            if (rigDesc.eyeExtent.width == 0 || rigDesc.eyeExtent.height == 0)
                rigDesc.eyeExtent = frameExtent();
            if (m_Options.renderWidth != 0 && m_Options.renderHeight != 0)
                rigDesc.eyeExtent = {m_Options.renderWidth, m_Options.renderHeight};
            if (auto ok = m_Vr.Initialize(m_Device, m_Frames, rigDesc); !ok)
            {
                std::fprintf(stderr, "[pvw] vr driver: %s\n", ok.error().message.c_str());
                return false;
            }
        }

        switchMode(m_Options.mode);
        if (!m_Mode && !m_NextMode)
        {
            std::fprintf(stderr, "[pvw] unknown mode: %s\n", m_Options.mode.c_str());
            return false;
        }
        // A failed session is not fatal; the simulator rig stays active.
        m_PendingEnterVr = m_Options.enterVr;
        return true;
    }

    void App::shutdown()
    {
        writePassCsv();
        if (!m_Device)
        {
            return;
        }
        m_Frames.WaitAll();
        m_Device.WaitIdle();

        if (m_SceneLoad)
        {
            // A download is stopped; the reader cannot be interrupted. The result is discarded.
            m_SceneLoad->fetch.transfer.cancel.store(true);
            if (m_SceneLoad->source.valid())
            {
                vrf::LogInfo("pvw: waiting for the scene reader to finish");
                m_SceneLoad->source.wait();
            }
            m_SceneLoad.reset();
        }
        m_NextMode.reset();
        if (m_Mode)
        {
            AppContext context = makeContext();
            m_Mode->onDetach(context);
            m_Mode.reset();
        }
        m_SharedAssets.clear(); // GPU buffers are released before the device
        m_Vr.ExitVr();          // destroys any live session while the device is still alive
#if defined(VRF_WITH_IMGUI)
        if (ImGui::GetCurrentContext())
        {
            // The detached windows are torn down first; this needs both the ImGui context and
            // the device that owns their swapchains.
            if (!m_ImGui.empty())
                m_ImGui.front().DisableViewports();
            if (m_Window)
                m_Window->ShutdownImGui();
            ImGui::DestroyContext();
        }
#endif
    }

    vrf::Extent2D App::frameExtent() const
    {
        if (m_Window)
            return m_Window->Extent();
        return {m_Options.renderWidth, m_Options.renderHeight};
    }

    void App::rebuildBackbuffers()
    {
        m_Backbuffers.clear();
        if (m_Options.headless)
        {
            // One offscreen target in the swapchain format takes the place of the swapchain
            // images. The modes render to their panels, so it only receives the clear.
            auto target =
                vrf::fg::Texture::Create(m_Device,
                                         {.extent = frameExtent(),
                                          .format = VriFormat_BGRA8_UNORM,
                                          .usage  = VriTextureUsage_ColorAttachment | VriTextureUsage_TransferSrc});
            if (target)
                m_Backbuffers.push_back(std::move(*target));
            else
                vrf::LogError("[pvw] headless target: {}", target.error().message);
            return;
        }
        for (uint32_t i = 0; i < m_Swapchain.TextureCount(); ++i)
        {
            m_Backbuffers.push_back(
                vrf::fg::Texture::Borrow(m_Device,
                                         m_Swapchain.Texture(i),
                                         {.extent = m_Swapchain.Extent(),
                                          .format = m_Swapchain.Format(),
                                          .usage  = VriTextureUsage_ColorAttachment},
                                         {VriAccess_None, VriLayout_Undefined, VriPipelineStage_None}));
        }
    }

    void App::applyPresentMode()
    {
        // Immediate is used for the uncapped mode. Mailbox also avoids the vsync wait but
        // discards frames at the refresh boundary.
        const VriPresentMode wanted =
            m_RenderSettings.presentation.vsync ? VriPresentMode_Fifo : VriPresentMode_Immediate;
        if (wanted == m_Swapchain.PresentMode())
        {
            return;
        }

        // Rebuilding the swapchain destroys the textures that the backbuffers borrow and that
        // in-flight command buffers reference.
        m_Frames.WaitAll();
        m_Device.WaitIdle();
        const bool switched = m_Swapchain.SetPresentMode(wanted);
        // The swapchain is rebuilt in both cases (at the previous mode on failure), so the
        // backbuffers are borrowed again.
        rebuildBackbuffers();
        if (!switched)
        {
            // Unsupported on this surface. The setting is restored so the switch is not retried
            // every frame.
            m_RenderSettings.presentation.vsync = m_Swapchain.PresentMode() == VriPresentMode_Fifo;
            vrf::LogWarning("[pvw] present mode unavailable; keeping {}",
                            m_RenderSettings.presentation.vsync ? "vsync" : "uncapped");
            return;
        }
        vrf::LogInfo("[pvw] present mode: {}", m_RenderSettings.presentation.vsync ? "Fifo (vsync)" : "Immediate");
    }
} // namespace pvw
