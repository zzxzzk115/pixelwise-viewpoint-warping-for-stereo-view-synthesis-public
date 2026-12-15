/*
 * Disk output of the application: frame dumps (.bmp) and the per-pass GPU timing CSV.
 */
#include <cstdio>
#include <fstream>
#include <vector>

#include <vrf/core/log.hpp>

#include "app.hpp"
#include "texture_io.hpp"

namespace pvw
{
    namespace
    {
        // Writes a 32-bit BMP. Rows are stored bottom-up in BGRA order; swapRedBlue converts
        // RGBA input.
        bool
        writeBmp(const std::string& path, const uint8_t* pixels, const vrf::Extent2D extent, const bool swapRedBlue)
        {
            FILE* file = std::fopen(path.c_str(), "wb");
            if (!file)
                return false;

            const uint32_t rowSize   = extent.width * 4;
            const uint32_t imageSize = rowSize * extent.height;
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
            put32(18, extent.width);
            put32(22, extent.height);
            header[26] = 1;
            header[28] = 32;
            put32(34, imageSize);
            std::fwrite(header, 1, sizeof(header), file);

            std::vector<uint8_t> row(rowSize);
            for (int32_t y = static_cast<int32_t>(extent.height) - 1; y >= 0; --y)
            {
                const uint8_t* src = pixels + static_cast<size_t>(y) * rowSize;
                if (!swapRedBlue)
                {
                    std::fwrite(src, 1, rowSize, file);
                    continue;
                }
                for (uint32_t x = 0; x < rowSize; x += 4)
                {
                    row[x + 0] = src[x + 2];
                    row[x + 1] = src[x + 1];
                    row[x + 2] = src[x + 0];
                    row[x + 3] = src[x + 3];
                }
                std::fwrite(row.data(), 1, rowSize, file);
            }
            std::fclose(file);
            std::printf("[pvw] frame dumped: %s (%ux%u)\n", path.c_str(), extent.width, extent.height);
            return true;
        }
    } // namespace

    void
    App::recordFrameDump(vrf::fg::RenderContext& renderContext, vrf::fg::Texture& backbuffer, VriCommandBuffer* cmd)
    {
        const auto     extent = backbuffer.GetExtent();
        const uint64_t size   = uint64_t {extent.width} * extent.height * 4;

        const VriBufferDesc readbackDesc {
            .size           = size,
            .usage          = VriBufferUsage_TransferDst,
            .memoryLocation = VriMemoryLocation_HostReadback,
        };
        if (!vrf::Succeeded(m_Device.Core().CreateBuffer(m_Device.Handle(), &readbackDesc, &m_DumpReadback)))
        {
            m_DumpReadback = nullptr;
            return;
        }

        // BMP stores BGRA. The swapchain is BGRA8 and Viewport panel textures are RGBA8, so the
        // channel order is taken from the texture format.
        const VriFormat format = backbuffer.GetFormat();
        m_DumpSwapRedBlue      = format == VriFormat_RGBA8_UNORM || format == VriFormat_RGBA8_SRGB;

        const auto previousState = backbuffer.state;
        renderContext.TransitionTexture(backbuffer,
                                        {VriAccess_CopySourceRead, VriLayout_CopySource, VriPipelineStage_Transfer});
        const VriBufferTextureCopyDesc copy {
            .texture = {.layerNum = 1,
                        .aspect   = VriImageAspect_Color,
                        .width    = extent.width,
                        .height   = extent.height,
                        .depth    = 1},
        };
        m_Device.Core().CmdReadbackTextureToBuffer(cmd, m_DumpReadback, backbuffer.Handle(), &copy);
        // A Viewport panel can be sampled by ImGui on a later frame, so its state is restored
        // after the readback. The caller transitions the swapchain image to Present.
        renderContext.TransitionTexture(backbuffer, previousState);
        // finishFrameDump() maps the buffer and writes the file after the submit.
    }

    void App::finishFrameDump(const vrf::Extent2D extent)
    {
        if (!m_DumpReadback)
        {
            return;
        }
        const uint64_t size = uint64_t {extent.width} * extent.height * 4;

        m_Frames.WaitAll();

        const auto* pixels = static_cast<const uint8_t*>(m_Device.Core().MapBuffer(m_DumpReadback, 0, size));
        if (pixels)
        {
            // With --dump-sequence the frame number is inserted before the extension.
            std::string path = m_ExtraDumpPath.empty() ? m_Options.dumpFrame : m_ExtraDumpPath;
            if (m_ExtraDumpPath.empty() && m_Options.dumpSequenceStart != 0)
            {
                char suffix[16];
                std::snprintf(suffix, sizeof(suffix), "_%04u", m_DumpFrameIndex);
                const auto dot = path.rfind('.');
                path.insert(dot == std::string::npos ? path.size() : dot, suffix);
            }
            if (!writeBmp(path, pixels, extent, m_DumpSwapRedBlue))
            {
                vrf::LogError("pvw: --dump-frame '{}' could not be opened for writing (a relative "
                              "path resolves against the working directory)",
                              path);
            }
            m_Device.Core().UnmapBuffer(m_DumpReadback);
        }
        m_Device.Core().DestroyBuffer(m_DumpReadback);
        m_DumpReadback = nullptr;
    }

    void App::accumulatePassZones()
    {
        if (m_Options.passCsv.empty() || !m_GpuProfiler.Enabled())
            return;
        // Results() lags by the number of frames in flight, which does not affect an average.
        // The warmup skips the frames that create pipelines.
        if (++m_PassCsvFrames <= kPassCsvWarmupFrames)
            return;
        for (const auto& zone : m_GpuProfiler.Results())
        {
            auto& acc = m_PassZones[zone.name];
            acc.milliseconds += zone.milliseconds;
            acc.depth = zone.depth;
            ++acc.frames;
        }
    }

    void App::writePassCsv() const
    {
        if (m_Options.passCsv.empty() || m_PassZones.empty())
            return;
        const std::string& path = m_Options.passCsv;
        std::ofstream      out {path, std::ios::trunc};
        if (!out)
        {
            vrf::LogError("pass csv: cannot write {}", path);
            return;
        }
        out << "pass,depth,ms,frames\n";
        // Whole-frame wall time, averaged after the same warmup.
        if (m_WallSamples != 0)
            out << "wallFrame,0," << m_WallMsSum / static_cast<double>(m_WallSamples) << ',' << m_WallSamples << '\n';
        for (const auto& [name, acc] : m_PassZones)
        {
            const double ms = acc.frames != 0 ? acc.milliseconds / static_cast<double>(acc.frames) : 0.0;
            out << name << ',' << acc.depth << ',' << ms << ',' << acc.frames << '\n';
        }
        vrf::LogInfo("pass csv: wrote {} passes to {}", m_PassZones.size(), m_Options.passCsv);
    }
} // namespace pvw
