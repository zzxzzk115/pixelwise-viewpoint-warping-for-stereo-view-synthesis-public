/*
 * Initial viewer pose, shared by all modes so that a scene opens from the same viewpoint.
 *
 * The pose is an eye position and a target in world space. VR composes it as a stage transform on
 * top of the tracked pose. The session's reference space is XR_REFERENCE_SPACE_TYPE_LOCAL, whose
 * origin is at head height, like the simulator rig's default head pose.
 */
#pragma once

#include <cmath>
#include <string>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "scene_profile.hpp"

namespace pvw
{
    struct SceneSpawn
    {
        glm::vec3 eye {6.885f, 1.394f, 0.155f};
        glm::vec3 target {3.98f, 1.21f, -0.58f};

        // World-from-rig transform for a rig whose origin is the viewer's head looking down -Z.
        // Yaw only, so the horizon stays level.
        [[nodiscard]] glm::mat4 stageTransform() const
        {
            const glm::vec3 toTarget = target - eye;
            const float     yaw      = std::atan2(-toTarget.x, -toTarget.z); // -Z is forward
            return glm::rotate(glm::translate(glm::mat4 {1.0f}, eye), yaw, glm::vec3 {0.0f, 1.0f, 0.0f});
        }
    };

    // The bounds are used only for scenes without a curated pose: the viewer stands inside the
    // bounds on the longest horizontal axis at eye height and looks level at the center.
    [[nodiscard]] inline SceneSpawn SpawnFor(const std::string& sceneOverride,
                                             const std::string& sceneProfile,
                                             const glm::vec3&   boundsMin,
                                             const glm::vec3&   boundsMax)
    {
        SceneSpawn          spawn;
        const SceneProfile* profile = FindSceneProfile(sceneProfile);
        const bool          curated = sceneOverride.empty() && profile != nullptr && profile->curatedSpawn;
        if (curated)
        {
            spawn.eye    = profile->eye;
            spawn.target = profile->target;
        }
        else
        {
            const glm::vec3 center    = (boundsMin + boundsMax) * 0.5f;
            const glm::vec3 size      = boundsMax - boundsMin;
            const glm::vec3 longAxis  = size.x >= size.z ? glm::vec3 {1.0f, 0.0f, 0.0f} : glm::vec3 {0.0f, 0.0f, 1.0f};
            const float     eyeHeight = boundsMin.y + glm::clamp(size.y * 0.30f, 0.5f, 2.0f * size.y);
            spawn.eye                 = center + longAxis * (glm::max(size.x, size.z) * 0.35f);
            spawn.eye.y               = eyeHeight;
            spawn.target              = {center.x, eyeHeight, center.z}; // level horizon
        }
        return spawn;
    }
} // namespace pvw
