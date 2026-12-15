// Settings that follow the scene profile, applied at startup and when the scene changes.
#include "scene_profile.hpp"

#include "light_presets.hpp"

namespace pvw
{
    bool ApplySceneProfile(const SceneProfile& profile, std::string_view areaLightProfile, RenderSettings& settings)
    {
        const uint32_t mapSize      = settings.shadow.mapSize;
        settings.shadow             = profile.shadow;
        settings.shadow.mapSize     = mapSize;
        settings.lighting.direction = profile.sunDirection;

        const std::string_view layout = areaLightProfile.empty() ? profile.areaLightProfile : areaLightProfile;
        auto&                  lights = settings.lighting.areaLights;
        if (layout == "vr")
            lights = makeVrAreaLights();
        else if (layout == "vr-sculpture")
            lights = makeVrSculptureAreaLights();
        else if (layout == "vr-key")
        {
            lights         = makeVrAreaLights();
            const auto key = makeSculptureKeyLight({8.6f, 1.9f, 1.9f}, {2.4f, 2.4f}, 10.0f);
            lights.insert(lights.end(), key.begin(), key.end());
        }
        else if (layout == "none")
            lights.clear();
        else
            return false;
        settings.lighting.areaLightsEnabled = !lights.empty();

        // The map is loaded when the mode starts; a map that cannot be read leaves the analytic
        // sky model.
        settings.lighting.environment.enabled = profile.sky;
        settings.lighting.environment.mapPath = profile.envMap;
        return true;
    }
} // namespace pvw
