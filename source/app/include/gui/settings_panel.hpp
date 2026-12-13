/*
 * The "Render Settings" window: an editor for the shared RenderSettings. Each settings group is
 * drawn by one function (src/gui/sections/settings_sections.hpp).
 */
#pragma once

#include "render_settings.hpp"

namespace pvw
{
    class SettingsPanel
    {
    public:
        // Draws the window titled `title`, editing `settings`. Controls that need a capability
        // missing from `caps` are disabled.
        void onImGui(const char* title, RenderSettings& settings, const RenderCaps& caps, bool* pOpen);
    };
} // namespace pvw
