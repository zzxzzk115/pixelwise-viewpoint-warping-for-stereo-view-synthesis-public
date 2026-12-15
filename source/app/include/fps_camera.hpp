/*
 * Free-fly camera driven by ImGui input: hold the right mouse button to look, WASD and QE to
 * move, Shift to boost, mouse wheel to change speed.
 */
#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#if defined(VRF_WITH_IMGUI)
#include <imgui.h>
#endif

namespace pvw
{
    class FpsCamera
    {
    public:
        void setPosition(const glm::vec3& position) { m_Position = position; }
        void lookAt(const glm::vec3& target)
        {
            const glm::vec3 direction = glm::normalize(target - m_Position);
            m_Yaw                     = std::atan2(direction.z, direction.x);
            m_Pitch                   = std::asin(glm::clamp(direction.y, -1.0f, 1.0f));
        }

        [[nodiscard]] const glm::vec3& position() const { return m_Position; }
        [[nodiscard]] float            speed() const { return m_Speed; }
        void                           setSpeed(const float speed) { m_Speed = speed; }

        // Angles in degrees for the GUI; the members are stored in radians.
        [[nodiscard]] float yawDegrees() const { return glm::degrees(m_Yaw); }
        [[nodiscard]] float pitchDegrees() const { return glm::degrees(m_Pitch); }
        void                setYawDegrees(const float yaw) { m_Yaw = glm::radians(yaw); }
        void                setPitchDegrees(const float pitch)
        {
            m_Pitch = glm::clamp(glm::radians(pitch), glm::radians(-89.0f), glm::radians(89.0f));
        }

        [[nodiscard]] glm::vec3 forward() const
        {
            return {std::cos(m_Pitch) * std::cos(m_Yaw), std::sin(m_Pitch), std::cos(m_Pitch) * std::sin(m_Yaw)};
        }

        [[nodiscard]] glm::mat4 viewMatrix() const
        {
            return glm::lookAt(m_Position, m_Position + forward(), glm::vec3 {0.0f, 1.0f, 0.0f});
        }

        // Reads ImGui input. Does nothing while the UI captures the keyboard or text input, or
        // without a UI (--headless).
        void update(const float dt)
        {
#if defined(VRF_WITH_IMGUI)
            if (ImGui::GetCurrentContext() == nullptr)
                return;
            const ImGuiIO& io = ImGui::GetIO();

            // Mouse look while the right button is held.
            if (ImGui::IsMouseDown(ImGuiMouseButton_Right) && !io.WantTextInput)
            {
                constexpr float kLookSensitivity = 0.0035f;
                m_Yaw += io.MouseDelta.x * kLookSensitivity;
                m_Pitch =
                    glm::clamp(m_Pitch - io.MouseDelta.y * kLookSensitivity, glm::radians(-89.0f), glm::radians(89.0f));

                // The wheel changes the speed while looking.
                if (io.MouseWheel != 0.0f)
                {
                    m_Speed = glm::clamp(m_Speed * (io.MouseWheel > 0 ? 1.2f : 1.0f / 1.2f), 0.05f, 200.0f);
                }
            }

            if (io.WantCaptureKeyboard)
            {
                return;
            }

            glm::vec3       move {0.0f};
            const glm::vec3 fwd   = forward();
            const glm::vec3 right = glm::normalize(glm::cross(fwd, glm::vec3 {0.0f, 1.0f, 0.0f}));
            if (ImGui::IsKeyDown(ImGuiKey_W))
                move += fwd;
            if (ImGui::IsKeyDown(ImGuiKey_S))
                move -= fwd;
            if (ImGui::IsKeyDown(ImGuiKey_D))
                move += right;
            if (ImGui::IsKeyDown(ImGuiKey_A))
                move -= right;
            if (ImGui::IsKeyDown(ImGuiKey_E))
                move += glm::vec3 {0.0f, 1.0f, 0.0f};
            if (ImGui::IsKeyDown(ImGuiKey_Q))
                move -= glm::vec3 {0.0f, 1.0f, 0.0f};

            if (glm::dot(move, move) > 0.0f)
            {
                const float boost = ImGui::IsKeyDown(ImGuiKey_LeftShift) ? 4.0f : 1.0f;
                m_Position += glm::normalize(move) * (m_Speed * boost * dt);
            }
#else
            (void)dt;
#endif
        }

    private:
        glm::vec3 m_Position {0.0f, 1.7f, 0.0f};
        float     m_Yaw {glm::radians(-90.0f)};
        float     m_Pitch {0.0f};
        float     m_Speed {3.0f};
    };
} // namespace pvw
