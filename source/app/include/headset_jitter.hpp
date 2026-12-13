/*
 * Simulated head micro-motion, for testing warping under camera motion.
 *
 * The jitter is a change of head pose: it is applied to the head pose and both eye views are
 * derived from the result. It is a function of the frame index at a nominal 90 Hz display rate,
 * so a capture is reproducible. The per-axis frequency ratios are incommensurate, which avoids a
 * short repeating path.
 *
 * applyHeadsetJitter converts the view to a quaternion and back, which is not bitwise exact.
 * Callers skip it when warp.headsetJitter is off.
 */
#pragma once

#include <cmath>
#include <cstdint>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/trigonometric.hpp>

namespace pvw
{
    struct HeadsetJitterSample
    {
        glm::vec3 position {0.0f};
        glm::quat rotation {1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 rotationEuler {0.0f}; // degrees, for the UI readout
    };

    inline constexpr float kHeadsetJitterRateHz = 90.0f;

    inline constexpr float kHeadsetJitterPositionAmplitude = 0.002f; // metres
    inline constexpr float kHeadsetJitterRotationAmplitude = 0.05f;  // degrees
    inline constexpr float kHeadsetJitterFrequency         = 1.65f;  // Hz

    [[nodiscard]] inline HeadsetJitterSample evaluateHeadsetJitter(const uint32_t frameIndex)
    {
        HeadsetJitterSample sample;

        constexpr float twoPi   = 6.28318530718f;
        const float     seconds = static_cast<float>(frameIndex) / kHeadsetJitterRateHz;
        const float     phase   = seconds * kHeadsetJitterFrequency * twoPi;

        sample.position      = kHeadsetJitterPositionAmplitude * glm::vec3 {std::sin(phase * 1.13f),
                                                                       0.45f * std::sin(phase * 1.71f + 1.2f),
                                                                       0.65f * std::sin(phase * 0.83f + 2.1f)};
        sample.rotationEuler = kHeadsetJitterRotationAmplitude * glm::vec3 {0.55f * std::sin(phase * 0.97f + 0.4f),
                                                                            std::sin(phase * 1.37f + 1.7f),
                                                                            0.35f * std::sin(phase * 1.89f + 2.6f)};
        sample.rotation      = glm::quat {glm::radians(sample.rotationEuler)};
        return sample;
    }

    [[nodiscard]] inline glm::mat4 applyHeadsetJitter(const glm::mat4& view, const HeadsetJitterSample& sample)
    {
        const glm::mat4 inverseView = glm::inverse(view);
        const glm::vec3 position    = glm::vec3 {inverseView[3]};
        const glm::quat rotation    = glm::quat_cast(glm::mat3 {inverseView});
        // The position offset is expressed in the head's frame.
        const glm::vec3 jitteredPosition = position + rotation * sample.position;
        const glm::quat jitteredRotation = rotation * sample.rotation;
        return glm::inverse(glm::translate(glm::mat4 {1.0f}, jitteredPosition) * glm::mat4_cast(jitteredRotation));
    }
} // namespace pvw
