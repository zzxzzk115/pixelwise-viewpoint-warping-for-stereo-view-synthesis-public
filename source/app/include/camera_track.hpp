/*
 * Keyframed camera track, evaluated as a function of the frame index. The viewpoint therefore
 * does not depend on frame time and a run is reproducible.
 *
 * File format, one keyframe per line, '#' comments:
 *
 *     px py pz  tx ty tz  frames  [easing]
 *
 * position, look-at target (world), frames to reach this keyframe from the previous one
 * (ignored on the first line, which is the start pose), easing in
 * {linear, quad, cubic, smoothstep, sine} (default smoothstep). Past the last keyframe the
 * track holds its final pose.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <vrf/core/log.hpp>

namespace pvw
{
    class CameraTrack
    {
    public:
        enum class Easing
        {
            Linear,
            QuadInOut,
            CubicInOut,
            SmoothStep,
            SineInOut,
        };

        struct Keyframe
        {
            glm::vec3 position {0.0f};
            glm::quat rotation {1.0f, 0.0f, 0.0f, 0.0f}; // camera-to-world
            uint32_t  frames {0};                        // from the previous keyframe to this one
            Easing    ease {Easing::SmoothStep};
        };

        // On failure `error` names the file and the reason, and the track stays empty.
        [[nodiscard]] bool load(const std::string& path, std::string& error)
        {
            m_Keyframes.clear();
            std::ifstream in {path};
            if (!in)
            {
                error = std::format("cannot open camera track '{}'", path);
                return false;
            }
            std::string line;
            size_t      lineNo = 0;
            while (std::getline(in, line))
            {
                ++lineNo;
                const auto hash = line.find('#');
                if (hash != std::string::npos)
                    line.resize(hash);
                std::istringstream fields {line};
                glm::vec3          position {};
                glm::vec3          target {};
                uint32_t           frames = 0;
                if (!(fields >> position.x >> position.y >> position.z >> target.x >> target.y >> target.z >> frames))
                {
                    if (line.find_first_not_of(" \t\r") == std::string::npos)
                        continue;
                    error = std::format("camera track '{}': line {} is not 'px py pz tx ty tz frames "
                                        "[easing]'",
                                        path,
                                        lineNo);
                    m_Keyframes.clear();
                    return false;
                }
                std::string easeToken;
                fields >> easeToken;
                Keyframe kf;
                kf.position = position;
                kf.rotation = lookAtRotation(position, target);
                kf.frames   = frames;
                kf.ease     = parseEasing(easeToken);
                m_Keyframes.push_back(kf);
            }
            if (m_Keyframes.size() < 2)
            {
                error = std::format("camera track '{}' has {} keyframes, need at least 2", path, m_Keyframes.size());
                m_Keyframes.clear();
                return false;
            }
            m_TotalFrames = 0;
            for (size_t i = 1; i < m_Keyframes.size(); ++i)
                m_TotalFrames += std::max(m_Keyframes[i].frames, 1u);
            vrf::LogInfo("camera track: {} - {} keyframes over {} frames", path, m_Keyframes.size(), m_TotalFrames);
            return true;
        }

        [[nodiscard]] bool     valid() const { return m_Keyframes.size() >= 2; }
        [[nodiscard]] size_t   keyframeCount() const { return m_Keyframes.size(); }
        [[nodiscard]] uint32_t totalFrames() const { return m_TotalFrames; }

        // View matrix at an absolute frame index; identical inputs give identical outputs, so
        // every configuration measured over the same frame range sees the same viewpoints.
        [[nodiscard]] glm::mat4 viewAt(const uint32_t frame) const
        {
            uint32_t segmentStart = 0;
            for (size_t i = 1; i < m_Keyframes.size(); ++i)
            {
                const Keyframe& kf         = m_Keyframes[i];
                const uint32_t  segmentLen = std::max(kf.frames, 1u);
                if (frame < segmentStart + segmentLen)
                {
                    const float     t    = static_cast<float>(frame - segmentStart) / static_cast<float>(segmentLen);
                    const float     e    = applyEasing(kf.ease, t);
                    const Keyframe& prev = m_Keyframes[i - 1];
                    // Identical endpoints are returned unchanged: mix(x, x, e) can round
                    // differently for different e and would move a static camera.
                    const glm::vec3 position =
                        prev.position == kf.position ? prev.position : glm::mix(prev.position, kf.position, e);
                    const glm::quat rotation =
                        prev.rotation == kf.rotation ? prev.rotation : glm::slerp(prev.rotation, kf.rotation, e);
                    return viewFrom(position, rotation);
                }
                segmentStart += segmentLen;
            }
            const Keyframe& last = m_Keyframes.back();
            return viewFrom(last.position, last.rotation);
        }

    private:
        [[nodiscard]] static glm::quat lookAtRotation(const glm::vec3& position, const glm::vec3& target)
        {
            // A target equal to the position falls back to looking down -Z.
            const glm::vec3 direction = target - position;
            const glm::vec3 forward =
                glm::dot(direction, direction) > 1e-12f ? glm::normalize(direction) : glm::vec3 {0, 0, -1};
            return glm::quatLookAt(forward, glm::vec3 {0, 1, 0});
        }

        [[nodiscard]] static glm::mat4 viewFrom(const glm::vec3& position, const glm::quat& rotation)
        {
            return glm::mat4_cast(glm::conjugate(rotation)) * glm::translate(glm::mat4 {1.0f}, -position);
        }

        [[nodiscard]] static Easing parseEasing(const std::string& token)
        {
            if (token == "linear")
                return Easing::Linear;
            if (token == "quad")
                return Easing::QuadInOut;
            if (token == "cubic")
                return Easing::CubicInOut;
            if (token == "sine")
                return Easing::SineInOut;
            return Easing::SmoothStep; // default
        }

        [[nodiscard]] static float applyEasing(const Easing ease, const float t)
        {
            switch (ease)
            {
                case Easing::Linear:
                    return t;
                case Easing::QuadInOut:
                    return t < 0.5f ? 2.0f * t * t : -2.0f * t * t + 4.0f * t - 1.0f;
                case Easing::CubicInOut:
                    return t < 0.5f ? 4.0f * t * t * t :
                                      0.5f * (2.0f * t - 2.0f) * (2.0f * t - 2.0f) * (2.0f * t - 2.0f) + 1.0f;
                case Easing::SineInOut:
                    return 0.5f * (1.0f - glm::cos(t * glm::pi<float>()));
                case Easing::SmoothStep:
                    break;
            }
            return glm::smoothstep(0.0f, 1.0f, t);
        }

        std::vector<Keyframe> m_Keyframes;
        uint32_t              m_TotalFrames {0};
    };
} // namespace pvw
