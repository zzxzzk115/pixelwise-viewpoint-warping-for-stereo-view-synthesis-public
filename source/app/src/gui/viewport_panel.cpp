// Contents of the Viewport window: a toolbar, the tiled views of the active mode and a pixel
// inspector.
#include "gui/viewport_panel.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif

namespace pvw
{
#if defined(VRF_WITH_IMGUI)
    namespace
    {
        // Largest size with the given aspect ratio that fits `region`, rounded to whole pixels.
        ImVec2 fitAspect(ImVec2 region, float aspect)
        {
            if (region.x <= 0.0f || region.y <= 0.0f || aspect <= 0.0f)
            {
                return region;
            }
            ImVec2 size;
            if (region.x / region.y > aspect) // height-constrained
            {
                size.y = region.y;
                size.x = region.y * aspect;
            }
            else // width-constrained
            {
                size.x = region.x;
                size.y = region.x / aspect;
            }
            size.x = std::round(size.x);
            size.y = std::round(size.y);
            return size;
        }

        // Ctrl+hover pixel inspector: a magnified, texel-aligned window around the cursor. The
        // panel shows the texture minified through a bilinear sampler, which averages away
        // single-texel detail. Requires Ctrl so both mouse buttons stay with the camera.
        void drawInspector(const ViewportView& v, ImVec2 rectMin, ImVec2 rectMax)
        {
            constexpr int   kTexels = 15; // window side in texels, odd so the cursor texel centres
            constexpr float kZoom   = 12.0f;

            const ImVec2 mouse = ImGui::GetIO().MousePos;
            const float  w     = static_cast<float>(v.extent.width);
            const float  h     = static_cast<float>(v.extent.height);
            const float  u     = (mouse.x - rectMin.x) / std::max(rectMax.x - rectMin.x, 1.0f);
            const float  t     = (mouse.y - rectMin.y) / std::max(rectMax.y - rectMin.y, 1.0f);
            const int    px    = std::clamp(static_cast<int>(u * w), 0, static_cast<int>(w) - 1);
            const int    py    = std::clamp(static_cast<int>(t * h), 0, static_cast<int>(h) - 1);

            // Texel-aligned window, shifted (not shrunk) at the image borders.
            const int    half = kTexels / 2;
            const int    x0   = std::clamp(px - half, 0, std::max(static_cast<int>(w) - kTexels, 0));
            const int    y0   = std::clamp(py - half, 0, std::max(static_cast<int>(h) - kTexels, 0));
            const ImVec2 uv0 {static_cast<float>(x0) / w, static_cast<float>(y0) / h};
            const ImVec2 uv1 {static_cast<float>(x0 + kTexels) / w, static_cast<float>(y0 + kTexels) / h};

            ImGui::BeginTooltip();
            const ImVec2 imagePos = ImGui::GetCursorScreenPos();
            ImGui::Image(reinterpret_cast<ImTextureID>(v.view), ImVec2 {kTexels * kZoom, kTexels * kZoom}, uv0, uv1);
            const float cx = imagePos.x + static_cast<float>(px - x0) * kZoom;
            const float cy = imagePos.y + static_cast<float>(py - y0) * kZoom;
            ImGui::GetWindowDrawList()->AddRect(
                ImVec2 {cx, cy}, ImVec2 {cx + kZoom, cy + kZoom}, IM_COL32(255, 255, 0, 255));
            ImGui::Text("(%d, %d) / %ux%u", px, py, v.extent.width, v.extent.height);
            ImGui::EndTooltip();
        }

        // Draws one view centered inside `region`. The SampledView() descriptor is used as the
        // ImTextureID. Empty slots render as a spacer.
        void drawView(const ViewportView& v, ImVec2 region)
        {
            if (v.view == nullptr || v.extent.width == 0 || v.extent.height == 0)
            {
                ImGui::Dummy(region);
                return;
            }
            const float  aspect = static_cast<float>(v.extent.width) / static_cast<float>(v.extent.height);
            const ImVec2 size   = fitAspect(region, aspect);
            const ImVec2 cursor = ImGui::GetCursorPos();
            ImGui::SetCursorPos(ImVec2 {cursor.x + (region.x - size.x) * 0.5f, cursor.y + (region.y - size.y) * 0.5f});
            ImGui::Image(reinterpret_cast<ImTextureID>(v.view), size);
            if (ImGui::GetIO().KeyCtrl && ImGui::IsItemHovered())
                drawInspector(v, ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
        }
    } // namespace
#endif

    vrf::Extent2D ViewportPanel::drawContents(const ViewportContent& content)
    {
#if defined(VRF_WITH_IMGUI)
        const std::vector<ViewportView>& views = content.views;
        const int                        n     = static_cast<int>(views.size());

        // Toolbar: "All" (tile every view) plus one radio button per view, and a right-aligned
        // Options menu with the save actions. Each label carries the view's resolution.
        const auto labelWithRes = [](const ViewportView& v) -> std::string {
            if (v.extent.width == 0 || v.extent.height == 0)
            {
                return v.label;
            }
            return v.label + " (" + std::to_string(v.extent.width) + "x" + std::to_string(v.extent.height) + ")";
        };
        bool rowHasItems = false;
        if (n > 1)
        {
            ImGui::RadioButton("All", &m_Selected, 0);
            for (int i = 0; i < n; ++i)
            {
                ImGui::SameLine();
                ImGui::RadioButton(labelWithRes(views[i]).c_str(), &m_Selected, i + 1);
            }
            rowHasItems = true;
        }
        else if (n == 1)
        {
            ImGui::TextDisabled("%s", labelWithRes(views[0]).c_str());
            rowHasItems = true;
        }
        bool anySave = false;
        for (const auto& v : views)
            anySave = anySave || static_cast<bool>(v.onSave);
        if (anySave)
        {
            const char* kOptionsLabel = "Options";
            if (rowHasItems)
                ImGui::SameLine(ImGui::GetContentRegionMax().x - ImGui::CalcTextSize(kOptionsLabel).x -
                                ImGui::GetStyle().FramePadding.x * 2.0f);
            if (ImGui::SmallButton(kOptionsLabel))
                ImGui::OpenPopup("viewport.options");
            if (ImGui::BeginPopup("viewport.options"))
            {
                for (const auto& v : views)
                {
                    if (!v.onSave)
                        continue;
                    const std::string item = "Save " + v.label;
                    if (ImGui::MenuItem(item.c_str()))
                        v.onSave();
                }
                if (n > 1 && ImGui::MenuItem("Save all"))
                {
                    for (const auto& v : views)
                        if (v.onSave)
                            v.onSave();
                }
                ImGui::EndPopup();
            }
        }
        if (rowHasItems || anySave)
        {
            ImGui::SameLine();
            ImGui::TextDisabled("(?)");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Ctrl+hover a view for the pixel inspector:\n"
                                  "a 15x15-texel window at 12x, texel-exact.");
            ImGui::Separator();
        }
        if (m_Selected < 0 || m_Selected > n)
        {
            m_Selected = 0;
        }

        const ImVec2 region = ImGui::GetContentRegionAvail();

        if (m_Selected == 0 || n == 1) // All: tile the views side by side
        {
            if (n > 0)
            {
                constexpr float splitter = 4.0f;
                // Columns are sized in proportion to each view's aspect ratio at equal height, so
                // a wider view such as the center view gets a wider column.
                auto aspectOf = [](const ViewportView& v) {
                    return v.extent.height > 0 ?
                               static_cast<float>(v.extent.width) / static_cast<float>(v.extent.height) :
                               1.0f;
                };
                float sumAspect = 0.0f;
                for (int i = 0; i < n; ++i)
                    sumAspect += aspectOf(views[i]);
                const float  avail = region.x - splitter * static_cast<float>(n - 1);
                const float  h     = std::min(region.y, avail / std::max(sumAspect, 1e-3f));
                const ImVec2 start = ImGui::GetCursorPos();
                float        x     = start.x;
                for (int i = 0; i < n; ++i)
                {
                    const float w = aspectOf(views[i]) * h;
                    ImGui::SetCursorPos(ImVec2 {x, start.y});
                    drawView(views[i], ImVec2 {w, region.y}); // full height -> vertically centered
                    x += w + splitter;
                }
            }
        }
        else // a single view selected from the toolbar
        {
            drawView(views[m_Selected - 1], region);
        }

        // Per-view display size: the extent at which a mode renders a view to show it 1:1. With
        // "All" this assumes n equal columns, which holds when the views share one extent. A
        // single selected view gets the whole region.
        ImVec2 target = region;
        if (m_Selected == 0 && n > 1)
        {
            constexpr float splitter = 4.0f; // matches the tiling above
            target.x                 = (region.x - splitter * static_cast<float>(n - 1)) / static_cast<float>(n);
        }
        return vrf::Extent2D {static_cast<uint32_t>(std::max(target.x, 0.0f)),
                              static_cast<uint32_t>(std::max(target.y, 0.0f))};
#else
        (void)content;
        return {};
#endif
    }
} // namespace pvw
