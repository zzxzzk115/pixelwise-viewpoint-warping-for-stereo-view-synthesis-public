/*
 * Built-in scene profiles: the spawn pose, shadow camera, sun direction and area-light layout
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
         .areaLightProfile = "none"},
    };
    inline constexpr size_t kSceneProfileCount = std::size(kSceneProfiles);

    [[nodiscard]] inline const SceneProfile* FindSceneProfile(const std::string_view id)
    {
        for (const auto& profile : kSceneProfiles)
            if (id == profile.id)
                return &profile;
        return nullptr;
    }
} // namespace pvw
