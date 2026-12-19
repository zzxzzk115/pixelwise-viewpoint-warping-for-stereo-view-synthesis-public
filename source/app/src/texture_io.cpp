// Texture readback to CPU memory and BMP output.
#include "texture_io.hpp"

#include <cstdio>
#include <vector>

#include <vrf/gpu/frame.hpp>

namespace pvw
{
    bool writeBmp(const std::string& path, const uint8_t* bgra, const uint32_t width, const uint32_t height)
    {
        FILE* file = std::fopen(path.c_str(), "wb");
        if (!file)
        {
            return false;
        }

        const uint32_t rowSize   = width * 4;
        const uint32_t imageSize = rowSize * height;
        const uint32_t offset    = 14 + 40;

        uint8_t header[54] = {'B', 'M'};
        auto    put32      = [&](const size_t at, const uint32_t v) {
            header[at]     = static_cast<uint8_t>(v);
            header[at + 1] = static_cast<uint8_t>(v >> 8);
            header[at + 2] = static_cast<uint8_t>(v >> 16);
            header[at + 3] = static_cast<uint8_t>(v >> 24);
        };
        put32(2, offset + imageSize);
        put32(10, offset);
        put32(14, 40);
        put32(18, width);
        put32(22, height);
        header[26] = 1;  // planes
        header[28] = 32; // bpp
        put32(34, imageSize);
        std::fwrite(header, 1, sizeof(header), file);

        // BMP rows are bottom-up.
        for (int32_t y = static_cast<int32_t>(height) - 1; y >= 0; --y)
        {
            std::fwrite(bgra + static_cast<size_t>(y) * rowSize, 1, rowSize, file);
        }
        std::fclose(file);
        return true;
    }

    vrf::Expected<void> readBmp(const std::string& path, uint32_t& width, uint32_t& height, std::vector<uint8_t>& rgba)
    {
        FILE* file = std::fopen(path.c_str(), "rb");
        if (!file)
            return vrf::MakeError("texture_io: cannot open " + path);
        uint8_t    header[54] {};
        const bool read  = std::fread(header, 1, sizeof(header), file) == sizeof(header);
        const auto get32 = [&](const size_t at) {
            return uint32_t {header[at]} | (uint32_t {header[at + 1]} << 8) | (uint32_t {header[at + 2]} << 16) |
                   (uint32_t {header[at + 3]} << 24);
        };
        const uint32_t offset      = get32(10);
        const int32_t  w           = static_cast<int32_t>(get32(18));
        const int32_t  h           = static_cast<int32_t>(get32(22));
        const uint32_t bpp         = uint32_t {header[28]} | (uint32_t {header[29]} << 8);
        const uint32_t compression = get32(30);
        // BI_RGB, or BI_BITFIELDS with the standard masks of a 32-bit image. 1- and 8-bit
        // images carry a palette, which keeps a sequence of hole masks small.
        const bool paletted = bpp == 1 || bpp == 8;
        if (!read || header[0] != 'B' || header[1] != 'M' || w <= 0 || h == 0 ||
            (bpp != 24 && bpp != 32 && !paletted) || (compression != 0 && !(compression == 3 && bpp == 32)))
        {
            std::fclose(file);
            return vrf::MakeError("texture_io: " + path + " is not an uncompressed 1-, 8-, 24- or 32-bit BMP");
        }
        width  = static_cast<uint32_t>(w);
        height = static_cast<uint32_t>(h < 0 ? -h : h);
        // The palette follows the info header: BGRX entries, as many as biClrUsed says, or 2^bpp.
        std::vector<uint8_t> palette;
        if (paletted)
        {
            const uint32_t used    = get32(46);
            const uint32_t entries = used != 0 && used <= (1u << bpp) ? used : (1u << bpp);
            palette.assign(size_t {1u << bpp} * 4, 0);
            std::fseek(file, static_cast<long>(14 + get32(14)), SEEK_SET);
            if (std::fread(palette.data(), 4, entries, file) != entries)
            {
                std::fclose(file);
                return vrf::MakeError("texture_io: " + path + " has a truncated palette");
            }
        }
        const uint32_t       rowSize = (width * bpp + 31u) / 32u * 4u;
        const uint32_t       bytes   = bpp / 8;
        std::vector<uint8_t> row(rowSize);
        rgba.assign(size_t {width} * height * 4, 0);
        std::fseek(file, static_cast<long>(offset), SEEK_SET);
        for (uint32_t r = 0; r < height; ++r)
        {
            if (std::fread(row.data(), 1, rowSize, file) != rowSize)
            {
                std::fclose(file);
                return vrf::MakeError("texture_io: " + path + " is truncated");
            }
            // Rows are bottom-up unless the height is negative.
            const uint32_t y   = h > 0 ? height - 1 - r : r;
            uint8_t*       out = rgba.data() + size_t {y} * width * 4;
            for (uint32_t x = 0; x < width; ++x)
            {
                if (paletted)
                {
                    const uint32_t index = bpp == 8 ? row[x] : (row[x >> 3] >> (7 - (x & 7))) & 1u;
                    const uint8_t* entry = palette.data() + size_t {index} * 4;
                    out[x * 4 + 0]       = entry[2];
                    out[x * 4 + 1]       = entry[1];
                    out[x * 4 + 2]       = entry[0];
                    out[x * 4 + 3]       = 255;
                    continue;
                }
                const uint8_t* in = row.data() + size_t {x} * bytes;
                out[x * 4 + 0]    = in[2];
                out[x * 4 + 1]    = in[1];
                out[x * 4 + 2]    = in[0];
                out[x * 4 + 3]    = 255;
            }
        }
        std::fclose(file);
        return {};
    }

    vrf::Expected<void> readbackTexture(vrf::RenderDevice& device, vrf::fg::Texture& texture, std::vector<uint8_t>& out)
    {
        const auto extent = texture.GetExtent();
        const auto format = texture.GetFormat();
        if (format != VriFormat_BGRA8_UNORM && format != VriFormat_RGBA8_UNORM)
        {
            return vrf::MakeError("texture_io: only BGRA8/RGBA8 snapshots are supported");
        }

        const uint64_t size = uint64_t {extent.width} * extent.height * 4;

        const VriBufferDesc readbackDesc {
            .size           = size,
            .usage          = VriBufferUsage_TransferDst,
            .memoryLocation = VriMemoryLocation_HostReadback,
        };
        VriBuffer* readback = nullptr;
        if (!vrf::Succeeded(device.Core().CreateBuffer(device.Handle(), &readbackDesc, &readback)))
        {
            return vrf::MakeError("texture_io: readback buffer creation failed");
        }

        auto frameResult = vrf::Frame::Create(device);
        if (!frameResult)
        {
            device.Core().DestroyBuffer(readback);
            return vrf::MakeError("texture_io: frame creation failed");
        }
        vrf::Frame frame = std::move(*frameResult);

        VriCommandBuffer* cmd = frame.Begin();
        {
            const auto previousState = texture.state;

            const VriTextureBarrierDesc toCopy {
                .texture = texture.Handle(),
                .before  = previousState,
                .after   = {VriAccess_CopySourceRead, VriLayout_CopySource, VriPipelineStage_Transfer},
                .aspect  = VriImageAspect_Color,
            };
            VriBarrierGroupDesc group {.textures = &toCopy, .textureNum = 1};
            device.Core().CmdBarrier(cmd, &group);

            const VriBufferTextureCopyDesc copy {
                .texture = {.layerNum = 1,
                            .aspect   = VriImageAspect_Color,
                            .width    = extent.width,
                            .height   = extent.height,
                            .depth    = 1},
            };
            device.Core().CmdReadbackTextureToBuffer(cmd, readback, texture.Handle(), &copy);

            const VriTextureBarrierDesc back {
                .texture = texture.Handle(),
                .before  = {VriAccess_CopySourceRead, VriLayout_CopySource, VriPipelineStage_Transfer},
                .after   = previousState,
                .aspect  = VriImageAspect_Color,
            };
            group = {.textures = &back, .textureNum = 1};
            device.Core().CmdBarrier(cmd, &group);
        }
        frame.Submit(); // synchronous

        const auto* pixels = static_cast<const uint8_t*>(device.Core().MapBuffer(readback, 0, size));
        if (!pixels)
        {
            device.Core().DestroyBuffer(readback);
            return vrf::MakeError("texture_io: MapBuffer failed");
        }
        out.assign(pixels, pixels + size);
        device.Core().UnmapBuffer(readback);
        device.Core().DestroyBuffer(readback);

        if (format == VriFormat_RGBA8_UNORM)
        {
            for (size_t i = 0; i < out.size(); i += 4)
            {
                std::swap(out[i], out[i + 2]); // RGBA -> BGRA
            }
        }
        return {};
    }

    vrf::Expected<void> saveTextureBmp(vrf::RenderDevice& device, vrf::fg::Texture& texture, const std::string& path)
    {
        std::vector<uint8_t> pixels;
        if (auto read = readbackTexture(device, texture, pixels); !read)
        {
            return read;
        }
        const auto extent = texture.GetExtent();
        if (!writeBmp(path, pixels.data(), extent.width, extent.height))
        {
            return vrf::MakeError("texture_io: cannot open " + path);
        }
        return {};
    }
} // namespace pvw
