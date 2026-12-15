/*
 * Built-in scene profiles: the spawn pose, shadow camera, sun direction, area-light layout and sky
 * that belong to a scene. These are world-space constants, so each scene carries its own. The
 * list of geometry parts of each profile is in stereo_pipeline.cpp.
 */
#pragma once

#include <string>
#include <string_view>

#include <glm/glm.hpp>

#include "render_settings.hpp"

namespace pvw
{
    struct SceneProfile
    {
        const char* id;                   // --scene-profile token
        bool        curatedSpawn {false}; // use eye/target below instead of a pose from the bounds
        glm::vec3   eye {0.0f};
        glm::vec3   target {0.0f};

        RenderSettings::Shadow shadow {};
        glm::vec3              sunDirection {0.09f, -0.9f, 0.0f};
        const char*            areaLightProfile {"vr"}; // default --area-light-profile
        // The distant environment is drawn where no geometry is visible (default --sky), from
        // envMap when that file exists and from the analytic sky model otherwise.
        bool        sky {false};
        const char* envMap {""};
    };

    inline constexpr SceneProfile kSceneProfiles[] {
        {.id           = "intel-sponza-tree",
         .curatedSpawn = true,
         .eye          = {6.885f, 1.394f, 0.155f},
         .target       = {3.98f, 1.21f, -0.58f}},
        {.id           = "intel-sponza-study",
         .curatedSpawn = true,
         .eye          = {6.885f, 1.394f, 0.155f},
         .target       = {3.98f, 1.21f, -0.58f}},
        {.id               = "bistro",
         .curatedSpawn     = true,
         .eye              = {-1.0f, 0.6f, 8.0f},
         .target           = {-6.0f, 0.6f, -0.66f},
         .shadow           = {.left = -50.0f, .right = 50.0f, .bottom = -50.0f, .top = 50.0f, .lightDistance = 30.0f},
         .areaLightProfile = "none",
         .sky              = true,
         .envMap           = "assets/textures/environment/citrus_orchard_puresky_4k.hdr"},
    };
    inline constexpr size_t kSceneProfileCount = std::size(kSceneProfiles);

    // Writes the settings that belong to a scene into `settings`: shadow camera (the shadow map
    // size is kept), sun direction, area lights and sky. A non-empty areaLightProfile replaces the
    // layout of the profile. Returns false for an unknown area-light layout.
    [[nodiscard]] bool
    ApplySceneProfile(const SceneProfile& profile, std::string_view areaLightProfile, RenderSettings& settings);

    [[nodiscard]] inline const SceneProfile* FindSceneProfile(const std::string_view id)
    {
        for (const auto& profile : kSceneProfiles)
            if (id == profile.id)
                return &profile;
        return nullptr;
    }
} // namespace pvw
