/*
 * Headset profiles for the desktop simulator: the per-eye render resolution, the per-eye
 * asymmetric projection and the IPD of the headsets evaluated in the paper (Table I), plus a few
 * plain resolutions.
 *
 * An entry with `id == nullptr` is not a headset: it sets a resolution only, `hasProjection` is
 * false and the modes use their symmetric default frustum. The application starts at index 1.
 */
#pragma once

#include <string_view>

#include <vrf/core/math.hpp> // vrf::Extent2D

#include "camera_projection.hpp"

namespace pvw
{
    // Origin of a profile's projection.
    enum class ProfileConfidence
    {
        None,     // not a headset entry
        Measured, // reported by the OpenXR runtime with the physical device connected
        Derived,  // computed from published figures; see `source`
    };

    struct HeadsetProfile
    {
        const char*       id;     // --headset-profile token; nullptr = not a headset
        const char*       name;   // GUI label
        vrf::Extent2D     perEye; // render resolution per eye, pixels
        bool              hasProjection {false};
        StereoTangents    projection {};
        float             defaultIpdM {0.0f}; // meters
        ProfileConfidence confidence {ProfileConfidence::None};
        const char*       source {""}; // where the numbers come from; shown in the log and GUI
    };

    // The resolution is the per-eye image size the runtime recommends to the application
    // (recommendedImageRect of xrEnumerateViewConfigurationViews), not the panel resolution. It is
    // larger than the panel because the submitted image is resampled by the lens-distortion
    // correction. The Valve Index has a 1440x1600 panel and a 2016x2240 recommendation.
    //
    // Tangents are stored signed as in FrustumTangents (left and down negative), per eye, left
    // eye first. The two eyes are stored separately because a runtime may report frusta that are
    // not mirror images. All orientations are parallel: the runtimes report no eye cant.
    inline constexpr HeadsetProfile kHeadsetProfiles[] = {
        {nullptr, "Desktop (fast) 1024", {1024, 1024}},
        {nullptr, "Reference 1440x1600 (measurements)", {1440, 1600}},
        // The two eyes are not mirror images: SteamVR reports left up 1.412552 and right up
        // 1.409471.
        {"valve-index",
         "Valve Index 2016x2240",
         {2016, 2240},
         true,
         {{{-1.54214406f, 1.05198121f, 1.412552f, -1.4101702f},
           {-1.05074668f, 1.54541838f, 1.40947068f, -1.41304827f}}},
         0.0700001046f,
         ProfileConfidence::Measured,
         "Valve Index: per-eye frustum and recommended image size reported by the SteamVR "
         "OpenXR runtime (2.16.7) with the device connected. Binocular horizontal FoV "
         "114.13 deg. The 0.070 m IPD is the user setting at capture time, not a device "
         "constant."},
        {"pimax-crystal",
         "Pimax Crystal 3234x3826",
         {3234, 3826},
         true,
         {{{-1.26409209f, 0.889501452f, 1.27426386f, -1.27426386f},
           {-0.889501452f, 1.26409209f, 1.27426386f, -1.27426386f}}},
         0.0623750351f,
         ProfileConfidence::Measured,
         "Pimax Crystal: per-eye frustum and recommended image size "
         "reported by the Pimax OpenXR runtime (0.1.0) "
         "with the device connected."},
        // Captured in the headset's Large FoV mode.
        {"pimax-8kx",
         "Pimax 8K X 6254x2962",
         {6254, 2962},
         true,
         {{{-5.75630283f, 0.945419133f, 1.58671796f, -1.58671796f},
           {-0.945419133f, 5.75630283f, 1.58671796f, -1.58671796f}}},
         0.0638055578f,
         ProfileConfidence::Measured,
         "Pimax 8K X in Large FoV mode: per-eye frustum and recommended image size reported by "
         "the Pimax OpenXR runtime (0.1.0) with the device connected. Binocular horizontal FoV "
         "160.29 deg."},
        // {0,0}: no fixed resolution. Desktop modes render at the Viewport panel's size.
        {nullptr, "Match viewport", {0, 0}},
    };

    inline constexpr int kHeadsetProfileCount =
        static_cast<int>(sizeof(kHeadsetProfiles) / sizeof(kHeadsetProfiles[0]));

    // Index of the profile whose id matches, or -1.
    [[nodiscard]] inline int FindHeadsetProfile(std::string_view id)
    {
        for (int i = 0; i < kHeadsetProfileCount; ++i)
            if (kHeadsetProfiles[i].id != nullptr && id == kHeadsetProfiles[i].id)
                return i;
        return -1;
    }
} // namespace pvw
