/*
 * Content of the "Viewport" window: the active mode's views (ViewportContent) as ImGui images,
 * aspect-preserving and centered, with a toolbar to select all or one view and a save menu. The
 * window itself is ViewportWindow (gui/viewport_window.hpp).
 */
#pragma once

#include "mode.hpp" // ViewportContent, ViewportView

namespace pvw
{
    class ViewportPanel
    {
    public:
        // Draws the toolbar and the views into the current ImGui window. Returns the size of the
        // image region, which is the extent a mode renders at for a 1:1 display.
        vrf::Extent2D drawContents(const ViewportContent& content);

    private:
        int m_Selected {0}; // toolbar selection: 0 = all views, i = view i - 1
    };
} // namespace pvw
