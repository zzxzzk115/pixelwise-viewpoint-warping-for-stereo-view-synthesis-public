/*
 * View-frustum culling for the geometry passes.
 */
#pragma once

#include <array>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace pvw
{
    // Axis-aligned bounds. A default-constructed box is inverted and reports Valid() == false;
    // an invalid box is never culled.
    struct Aabb
    {
        glm::vec3 min {1.0f};
        glm::vec3 max {-1.0f};

        [[nodiscard]] bool Valid() const noexcept { return min.x <= max.x && min.y <= max.y && min.z <= max.z; }
        void               Add(const glm::vec3& p) noexcept
        {
            if (!Valid())
            {
                min = p;
                max = p;
                return;
            }
            min = glm::min(min, p);
            max = glm::max(max, p);
        }
    };

    class Frustum
    {
    public:
        Frustum() = default;

        // Extracts the six clip planes from a view-projection matrix (Gribb and Hartmann, 2001).
        // Works for perspective and orthographic matrices, so the shadow pass uses it with the
        // light-space matrix. Assumes a [0,1] clip depth range (RH_ZO projections): the near
        // plane is row 2 and the far plane is row 3 - row 2.
        explicit Frustum(const glm::mat4& viewProjection)
        {
            const glm::mat4 m = glm::transpose(viewProjection); // rows as vec4
            m_planes[0]       = m[3] + m[0];                    // left
            m_planes[1]       = m[3] - m[0];                    // right
            m_planes[2]       = m[3] + m[1];                    // bottom
            m_planes[3]       = m[3] - m[1];                    // top
            m_planes[4]       = m[2];                           // near (z >= 0 for RH_ZO)
            m_planes[5]       = m[3] - m[2];                    // far
            for (glm::vec4& plane : m_planes)
            {
                const float length = glm::length(glm::vec3 {plane});
                if (length > 0.0f)
                    plane /= length;
            }
            m_valid = true;
        }

        [[nodiscard]] bool Valid() const noexcept { return m_valid; }

        // Conservative test: rejects a box only when it lies entirely outside one plane.
        [[nodiscard]] bool Intersects(const Aabb& box) const noexcept
        {
            if (!m_valid || !box.Valid())
                return true;
            for (const glm::vec4& plane : m_planes)
            {
                // The box corner farthest along the plane normal. If it is behind the plane,
                // every corner is.
                const glm::vec3 n {plane};
                const glm::vec3 support {n.x >= 0.0f ? box.max.x : box.min.x,
                                         n.y >= 0.0f ? box.max.y : box.min.y,
                                         n.z >= 0.0f ? box.max.z : box.min.z};
                if (glm::dot(n, support) + plane.w < 0.0f)
                    return false;
            }
            return true;
        }

    private:
        std::array<glm::vec4, 6> m_planes {};
        bool                     m_valid {false};
    };

    // Transforms a box by its eight corners and returns the bounds of the result.
    [[nodiscard]] inline Aabb TransformAabb(const Aabb& box, const glm::mat4& model)
    {
        if (!box.Valid())
            return box;
        Aabb out;
        for (int i = 0; i < 8; ++i)
        {
            const glm::vec3 corner {
                (i & 1) ? box.max.x : box.min.x, (i & 2) ? box.max.y : box.min.y, (i & 4) ? box.max.z : box.min.z};
            out.Add(glm::vec3 {model * glm::vec4 {corner, 1.0f}});
        }
        return out;
    }
} // namespace pvw
