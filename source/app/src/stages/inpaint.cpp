// Pull-push inpainting of the warped image (Sec. V-D, supplementary Sec. 1.4).

#include "stages/inpaint.hpp"

#include <vrf/core/log.hpp>

namespace pvw
{
    void PullPushInpaint::attach(AppContext& context)
    {
        m_Pass    = std::make_unique<PullPushInpaintPass>(context.device, context.shaders);
        m_SkyPass = std::make_unique<PullPushInpaintPass>(context.device, context.shaders);
    }

    void PullPushInpaint::detach()
    {
        m_Pass.reset();
        m_SkyPass.reset();
    }

    FrameGraphResource PullPushInpaint::addPasses(const InpaintContext& ctx)
    {
        PullPushInpaintPass::Settings settings;
        settings.useComputeWarping = ctx.computeWarping;
        settings.depthAware        = ctx.settings.inpaint.depthAware;
        settings.gridSize          = ctx.settings.inpaint.gridSize;
        settings.scanlineFill      = ctx.settings.disocclusion.depthFilling;
        settings.depthThreshold    = ctx.settings.inpaint.depthThreshold;

        if (settings.depthThreshold != m_LoggedThreshold)
        {
            m_LoggedThreshold = settings.depthThreshold;
            vrf::LogInfo("pvw: pull-push depth threshold {:.5f}", settings.depthThreshold);
        }

        auto input = ctx.warped;
        // With a skybox, a separate sky pass (skyMode 1) fills sky-guided holes from known sky
        // before the finite-depth pass (skyMode 2) fills the remaining holes.
        if (settings.depthAware && ctx.settings.lighting.environment.enabled)
        {
            auto skySettings    = settings;
            skySettings.skyMode = 1;
            input               = m_SkyPass->addPass(ctx.fg, input, skySettings);
            settings.skyMode    = 2;
        }
        const auto result = m_Pass->addPass(ctx.fg, input, settings);

        if (ctx.debug)
            ctx.debug->inpainted = result;
        return result;
    }
} // namespace pvw
