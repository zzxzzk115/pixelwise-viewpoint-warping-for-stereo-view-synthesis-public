// RMSE, PSNR, SSIM (Wang et al., 2004) and FLIP (Andersson et al., 2020) of a synthesized image
// against its reference, computed on the GPU. The reductions use no atomics, so the totals are
// bitwise reproducible. The passes are expensive and are not meant for timed frames.
#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include <fg/Fwd.hpp>

#include <vrf/fg/texture.hpp>

#include "image_metrics.hpp"
#include "pass_base.hpp"
#include "shader_cache.hpp"

namespace pvw
{
    class MetricsPass final : public PassBase<MetricsPass>
    {
        friend class PassBase<MetricsPass>;

    public:
        MetricsPass(vrf::RenderDevice& device, const ShaderCache& shaders) : PassBase {device}, m_Shaders {shaders} {}
        ~MetricsPass();

        MetricsPass(const MetricsPass&)            = delete;
        MetricsPass& operator=(const MetricsPass&) = delete;

        // `holeMask` is 1 where the pixel was a disocclusion. Neither input is written. With
        // `errorMap` the per-pixel FLIP error is also written, magma-mapped over the full frame,
        // and its texture is returned (-1 otherwise).
        FrameGraphResource addPass(FrameGraph&        fg,
                                   FrameGraphResource reference,
                                   FrameGraphResource test,
                                   FrameGraphResource holeMask,
                                   vrf::Extent2D      extent,
                                   bool               errorMap = false);

        // Temporal difference against the previous frame; see ImageMetrics::flicker. It must run
        // on consecutive frames, and a gap in `frameIndex` resets the history. The result
        // accumulates on the GPU and is read back with the next addPass. With `recordReadback`
        // the accumulator is also copied out this frame, for readFlickerRaw().
        void addFlickerPass(FrameGraph&        fg,
                            FrameGraphResource reference,
                            FrameGraphResource test,
                            FrameGraphResource holeMask,
                            vrf::Extent2D      extent,
                            uint32_t           frameIndex,
                            bool               recordReadback = false);

        // The caller must have waited for the frame that recorded addPass to complete.
        [[nodiscard]] ImageMetrics read() const;

        // Running totals of the flicker accumulator: sums over three channels and pixel-frame
        // counts since the last reset. Same wait requirement as read(). The difference of two
        // consecutive readings gives the per-frame flicker.
        struct FlickerRaw
        {
            double sumFrame {0.0};
            double cntFrame {0.0};
            double sumHole {0.0};
            double cntHole {0.0};
            bool   valid {false};
        };
        [[nodiscard]] FlickerRaw readFlickerRaw() const;

        enum class Kind : uint32_t
        {
            Metrics,       // per-pixel RMSE terms + SSIM
            Reduce,        // sum the per-workgroup partials into the accumulator
            FlipPrefilter, // FLIP, horizontal half of both convolutions
            FlipFinal,     // FLIP, vertical half + the error
            Flicker,       // temporal difference against the previous frame
        };
        struct PipelineDesc
        {
            Kind kind {Kind::Metrics};
            bool errorMap {false}; // FlipFinal only: the ERROR_MAP variant adds a binding
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, static_cast<uint32_t>(d.kind));
            hashCombine(h, d.errorMap);
            return h;
        }

    private:
        // The metric and flicker passes write the same accumulator.
        [[nodiscard]] bool ensureAccumulator();

        // `last` marks the reduce pass that records the readback copy. It cannot be derived from
        // `slot`, because the last writer differs with and without the flicker pass.
        void addReducePass(FrameGraph&,
                           FrameGraphResource         partials,
                           FrameGraphResource         accumId,
                           const vrf::ResolvedShader& reduce,
                           uint32_t                   count,
                           uint32_t                   offset,
                           int32_t                    slot,
                           bool                       accumulate,
                           bool                       last,
                           const char*                name);

        FrameGraphResource addFlipPasses(FrameGraph&,
                                         FrameGraphResource reference,
                                         FrameGraphResource test,
                                         vrf::Extent2D      extent,
                                         FrameGraphResource holeMask,
                                         FrameGraphResource accumId,
                                         uint32_t           groupsX,
                                         uint32_t           numGroups,
                                         bool               errorMap);

        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;

        // Accumulator. Persistent, and a texture because the framegraph imports textures only.
        vrf::fg::Texture m_Accum;
        VriBuffer*       m_Readback {nullptr};

        // Flicker history: the previous frame's reference and test images and its frame index.
        static constexpr uint32_t kNoHistory = UINT32_MAX;
        vrf::fg::Texture          m_PrevReference;
        vrf::fg::Texture          m_PrevTest;
        vrf::Extent2D             m_HistoryExtent {};
        uint32_t                  m_HistoryFrame {kNoHistory};
    };
} // namespace pvw
