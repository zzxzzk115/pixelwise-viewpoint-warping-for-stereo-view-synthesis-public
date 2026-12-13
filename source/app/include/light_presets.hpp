/*
 * Deterministic light layouts shared by the command line and the settings panel.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "render_settings.hpp"

namespace pvw
{
    // Point lights distributed along the Sponza hall.
    [[nodiscard]] inline std::vector<RenderSettings::PointLight> makeBenchmarkPointLights(uint32_t count)
    {
        count = std::min(count, 128u);
        std::vector<RenderSettings::PointLight> lights;
        lights.reserve(count);
        constexpr float twoPi = 6.2831853071795864769f;
        for (uint32_t i = 0; i < count; ++i)
        {
            const float     t   = count > 1 ? static_cast<float>(i) / static_cast<float>(count - 1) : 0.5f;
            const float     x   = -11.0f + 22.0f * t;
            const float     z   = (i % 2u == 0u) ? -3.0f : 3.0f;
            const float     y   = 2.0f + 3.0f * static_cast<float>((i / 2u) % 2u);
            const float     hue = static_cast<float>(i) / static_cast<float>(std::max(count, 1u));
            const glm::vec3 color {
                0.6f + 0.4f * std::cos(hue * twoPi),
                0.6f + 0.4f * std::cos((hue + 0.333f) * twoPi),
                0.6f + 0.4f * std::cos((hue + 0.666f) * twoPi),
            };
            lights.push_back({
                .position  = {x, y, z},
                .color     = glm::clamp(color, glm::vec3 {0.2f}, glm::vec3 {1.0f}),
                .intensity = 6.0f,
                .radius    = 6.0f,
            });
        }
        return lights;
    }

    // Rectangular area lights forming the letters V and R.
    [[nodiscard]] inline std::vector<RenderSettings::AreaLight> makeVrAreaLights()
    {
        constexpr glm::vec3 gold {1.0f, 0.84f, 0.0f};
        return {
            // V, centered near x = -1.0. The strokes are rotated bars; the bottom cap closes the
            // vertex.
            {{-1.60f, 1.50f, -2.25f}, 3.1f, 0.3f, 0.0f, 0.792f, gold, 10.0f, true}, // left stroke
            {{-0.45f, 1.50f, -2.25f}, 3.1f, 0.3f, 0.0f, 0.208f, gold, 10.0f, true}, // right stroke
            {{-1.00f, 0.15f, -2.25f}, 0.6f, 0.3f, 0.0f, 0.000f, gold, 10.0f, true}, // bottom cap
            // R, centered near x = +1.2.
            {{1.20f, 1.50f, -2.25f}, 0.4f, 3.00f, 0.0f, 0.000f, gold, 10.0f, true}, // vertical stroke
            {{2.00f, 2.85f, -2.25f}, 1.2f, 0.30f, 0.0f, 0.000f, gold, 10.0f, true}, // top bar
            {{2.00f, 1.50f, -2.25f}, 1.2f, 0.30f, 0.0f, 0.000f, gold, 10.0f, true}, // middle bar
            {{2.75f, 2.18f, -2.25f}, 0.3f, 1.05f, 0.0f, 0.000f, gold, 10.0f, true}, // bowl right side
            {{1.95f, 0.75f, -2.25f}, 2.1f, 0.30f, 0.0f, 0.875f, gold, 10.0f, true}, // diagonal leg
            {{1.95f, 0.65f, -2.25f}, 2.1f, 0.20f, 0.0f, 0.875f, gold, 10.0f, true}, // leg, parallel offset
        };
    }

    // The V and R strokes plus a fill light for the sculpture, appended at index 9. rotY and
    // rotZ are in turns.
    [[nodiscard]] inline std::vector<RenderSettings::AreaLight> makeVrSculptureAreaLights()
    {
        auto lights = makeVrAreaLights();
        lights.push_back(
            {{7.6f, 2.0f, 0.0f}, 2.0f, 2.0f, 0.138f, 0.0f, {1.0f, 247.0f / 255.0f, 209.0f / 255.0f}, 1.9f, false});
        return lights;
    }

    // A single key light for the sculpture.
    [[nodiscard]] inline std::vector<RenderSettings::AreaLight>
    makeSculptureKeyLight(const glm::vec3 position, const glm::vec2 size, const float intensity)
    {
        constexpr glm::vec3 warmStone {0.96f, 0.77f, 0.61f};
        return {{position, size.x, size.y, 0.25f, 0.0f, warmStone, intensity, true}};
    }

} // namespace pvw
