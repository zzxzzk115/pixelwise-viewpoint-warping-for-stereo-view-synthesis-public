/*
 * Value types passed between the pipeline stages.
 */
#pragma once

#include <fg/Fwd.hpp>

namespace pvw
{
    // A directly rendered view: its lit HDR color and the buffers the warp and the inpainting
    // read.
    struct ReferenceView
    {
        FrameGraphResource color {-1};        // color before FXAA; the warp source
        FrameGraphResource displayColor {-1}; // color after FXAA, for display
        FrameGraphResource depth {-1};
        FrameGraphResource normal {-1};
        FrameGraphResource metallicRoughnessAO {-1};
        // Geometry identifiers sampled by the backward pass. Always the G-buffer channel: the
        // shader declares the binding unconditionally, so it is bound even when
        // disocclusion.visibilityBufferWarping is off.
        FrameGraphResource sourceVisibility {-1};
        FrameGraphResource cameraBlock {-1};
    };

    // Intermediate targets for debug views and metrics. Each stage fills the fields it produces.
    // Stages take a pointer, which is null when nothing is inspected.
    struct WarpDebug
    {
        FrameGraphResource holeMask {-1};
        FrameGraphResource forwardDepth {-1}; // depth payload after depth filling
        // Hole mask and depth of the forward pass before depth filling. Filled only while that
        // intermediate view is shown and depth filling is on.
        FrameGraphResource unfilledHoleMask {-1};
        FrameGraphResource unfilledDepth {-1};
        FrameGraphResource warped {-1};    // warp output before inpainting
        FrameGraphResource inpainted {-1}; // inpainting result
        // Updates the forward pass issued per target pixel. Filled only while that intermediate
        // view is shown.
        FrameGraphResource writeCount {-1};
    };
} // namespace pvw
