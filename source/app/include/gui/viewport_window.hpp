/*
 * The dockable "Viewport" window around ViewportPanel. It owns sizing and input:
 *   - renderExtent(): the panel's image region, committed once it has been stable for a few
 *     frames. Modes render their views at this size, so the displayed image is 1:1.
 *   - interacting(): whether the viewport owns pointer input (hovered or focused, or a
 *     right-button drag started inside it). Modes read camera input only then.
 */
#pragma once

#if defined(VRF_WITH_IMGUI)

#include <functional>

#include <vrf/ui/ui_window.hpp>

#include "app_context.hpp"
#include "gui/viewport_panel.hpp"
#include "mode.hpp"

namespace pvw
{
    class ViewportWindow final : public vrf::ui::UIWindow<AppContext>
    {
    public:
        using ContentProvider = std::function<ViewportContent()>;
        explicit ViewportWindow(ContentProvider provider);

        void onDraw(AppContext&) override;
        void onClosed(AppContext&) override;

        // Debounced image-region extent; zero until the first stable size. Copied into
        // AppContext::viewportExtent.
        [[nodiscard]] vrf::Extent2D renderExtent() const noexcept { return m_StableExtent; }
        // Copied into AppContext::viewportInteract.
        [[nodiscard]] bool interacting() const noexcept { return m_Interact; }

    private:
        ContentProvider m_Provider;
        ViewportPanel   m_Panel;

        vrf::Extent2D m_StableExtent {};
        vrf::Extent2D m_PendingExtent {};
        uint32_t      m_StableFrames {0};

        bool m_Interact {false};
        bool m_CameraLatch {false}; // right-button drag that started inside the viewport
    };
} // namespace pvw

#endif // VRF_WITH_IMGUI
