/*
 * Synchronous texture readback and BMP output. Each call submits its own command buffer and
 * waits for it; call outside frame recording.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <vrf/core/result.hpp>
#include <vrf/fg/texture.hpp>
#include <vrf/gpu/render_device.hpp>

namespace pvw
{
    // Writes an uncompressed 32-bit BMP. Supports BGRA8 and RGBA8 textures; RGBA is swizzled on
    // the CPU. The texture's tracked state is used and restored.
    [[nodiscard]] vrf::Expected<void> saveTextureBmp(vrf::RenderDevice&, vrf::fg::Texture&, const std::string& path);

    // Raw pixel readback into `out` (size = width*height*4). Same constraints.
    [[nodiscard]] vrf::Expected<void> readbackTexture(vrf::RenderDevice&, vrf::fg::Texture&, std::vector<uint8_t>& out);

    // Writes pixels in BGRA byte order as a BMP.
    [[nodiscard]] bool writeBmp(const std::string& path, const uint8_t* bgra, uint32_t width, uint32_t height);

    // Reads an uncompressed 24- or 32-bit BMP into `rgba` (RGBA8, top row first).
    [[nodiscard]] vrf::Expected<void>
    readBmp(const std::string& path, uint32_t& width, uint32_t& height, std::vector<uint8_t>& rgba);
} // namespace pvw
