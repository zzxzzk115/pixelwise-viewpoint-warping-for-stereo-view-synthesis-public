// The Viewport window: debounced render-target size and camera input ownership.
#include "gui/viewport_window.hpp"

#if defined(VRF_WITH_IMGUI)

#include <utility>

#include <imgui.h>

namespace pvw
{
    namespace
    {
        // A dock-splitter drag changes the size every frame. A render-target size is committed
        // only after it has been stable for this many frames.
        constexpr uint32_t kResizeStableFrames = 3;
    } // namespace

    ViewportWindow::ViewportWindow(ContentProvider provider) :
        vrf::ui::UIWindow<AppContext> {"Viewport"}, m_Provider {std::move(provider)}
    {}

    void ViewportWindow::onDraw(AppContext&)
    {
        const bool expanded =
            ImGui::Begin(title(), &open(), ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        if (!expanded)
        {
            m_Interact    = false;
            m_CameraLatch = false;
            ImGui::End();
            return;
        }

        const ViewportContent content = m_Provider ? m_Provider() : ViewportContent {};
        const vrf::Extent2D   region  = m_Panel.drawContents(content);

        // Debounced resize: record a new candidate size and commit it once it is stable.
        if (region.width > 0 && region.height > 0)
        {
            if (region != m_PendingExtent)
            {
                m_PendingExtent = region;
                m_StableFrames  = 0;
            }
            else if (m_StableFrames < kResizeStableFrames && ++m_StableFrames == kResizeStableFrames)
            {
                m_StableExtent = m_PendingExtent;
            }
        }

        // Camera input ownership. The latch keeps a right-button look-drag that started inside
        // the viewport active while the button is held, even when the cursor leaves the window.
        // Otherwise interaction requires the window hovered or focused and no active text field.
        const bool hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
        const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
        const bool rmbDown = ImGui::IsMouseDown(ImGuiMouseButton_Right);
        m_CameraLatch      = rmbDown && (m_CameraLatch || hovered);
        m_Interact         = m_CameraLatch || ((hovered || focused) && !ImGui::GetIO().WantTextInput);

        ImGui::End();
    }

    void ViewportWindow::onClosed(AppContext&)
    {
        m_StableExtent  = {};
        m_PendingExtent = {};
        m_StableFrames  = 0;
        m_Interact      = false;
        m_CameraLatch   = false;
    }
} // namespace pvw

#endif // VRF_WITH_IMGUI
