/*
 * Interface of a runtime mode (debug, vr, benchmark). Modes are created by the ModeRegistry,
 * selected with --mode or from the GUI, and add their passes to the frame's framegraph.
 */
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <fg/FrameGraph.hpp>

#include "app_context.hpp"
#include "image_metrics.hpp"

namespace pvw
{
    // One of a mode's outputs shown in the Viewport panel: a label, a sampled descriptor
    // (fg::Texture::SampledView(), usable as an ImGui ImTextureID) and the texture's size. The
    // views are shown left to right in list order; center warping supplies Left, Center, Right.
    struct ViewportView
    {
        std::string           label;
        VriDescriptor*        view {nullptr}; // null = not ready yet
        vrf::Extent2D         extent {};
        std::function<void()> onSave {}; // "Save image" context-menu hook
        // Texture behind the panel, read back at render resolution by --dump-view.
        vrf::fg::Texture* texture {nullptr};
    };

    struct ViewportContent
    {
        std::vector<ViewportView> views; // in display order

        [[nodiscard]] bool empty() const noexcept
        {
            for (const auto& v : views)
            {
                if (v.view != nullptr)
                {
                    return false;
                }
            }
            return true;
        }
    };

    class IMode
    {
    public:
        virtual ~IMode() = default;

        virtual void onAttach(AppContext&) {}
        virtual void onDetach(AppContext&) {}

        virtual void onUpdate(AppContext&) {}

        // Desktop path: add passes that render into the window backbuffer, which is already
        // imported into the graph. ImGui is composited afterwards.
        virtual void onRenderDesktop(AppContext&, FrameGraph&, FrameGraphResource /*backbuffer*/) {}

        // Stereo path (simulator rig or XR session): add passes that render into the frame's
        // two-layer eye target, which is already imported into the graph.
        virtual void
        onRenderStereo(AppContext&, FrameGraph&, FrameGraphResource /*eyeTarget*/, const vrf::xr::StereoFrame&)
        {}

        // Whether this mode renders through the stereo rig.
        [[nodiscard]] virtual bool wantsStereo() const { return false; }

        // True to have the application reload the shared scene before this mode attaches.
        // Benchmark mode does this so a timed run starts from newly created GPU resources.
        [[nodiscard]] virtual bool wantsFreshScene() const { return false; }

        // Draws a tool window owned by the mode.
        virtual void onGui(AppContext&) {}

        // Draws the mode's controls inside the application's Controls window, under a separator
        // the mode draws itself.
        virtual void onControlsGui(AppContext&) {}

        // Views for the Viewport panel. Empty by default: the mode then renders to the
        // backbuffer or runs headless. Interactive modes render each view into a persistent
        // fg::Texture left in the ShaderResource state and return its SampledView().
        virtual ViewportContent viewportContent() { return {}; }

        // Batch modes return false to stop the application when they are done.
        [[nodiscard]] virtual bool keepRunning() const { return true; }

        // Reconstruction-quality readout for the Stats panel (RenderSettings::debug.liveMetrics).
        // Inactive by default.
        [[nodiscard]] virtual LiveMetrics liveMetrics() const { return {}; }
    };

    using ModePtr = std::unique_ptr<IMode>;
} // namespace pvw
