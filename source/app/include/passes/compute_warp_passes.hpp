/*
 * Compute passes of the pixel-wise warp (Sec. IV): forward depth projection (supplementary
 * Alg. 1), scanline depth filling (Alg. 2) and backward color reconstruction (Alg. 3).
 *
 * The passes share a payload buffer with one 32-bit entry per target pixel: bit 31 is the hole
 * flag, bits 0-30 hold the normalized depth.
 */
#pragma once

#include <fg/Fwd.hpp>

#include "pass_base.hpp"
#include "render_settings.hpp"
#include "shader_cache.hpp"
#include "upload_blocks.hpp"

namespace pvw
{
    struct ForwardWarpData
    {
        FrameGraphResource holeDepthPayload {-1};
        // Payload updates issued per target pixel; created only when the pass counts them.
        FrameGraphResource writeCount {-1};
    };

    struct BackwardWarpData
    {
        FrameGraphResource backward {-1}; // warped color, pull-push alpha encoding
        FrameGraphResource holeMask {-1};
    };

    struct BackwardWarpSettings
    {
        // Relative depth tolerances of supplement Eq. (1)-(2).
        float    depthSimilarityThreshold {0.001f};             // t_s, surface agreement
        float    depthDisparityThreshold4PostFix {0.01f};       // t_o, outlier detection
        float    depthDisparityThreshold4SamplingColor {0.01f}; // t_c, color filtering
        bool     pointSampling {false};                         // point-sample color instead of filtered bilinear
        bool     depthAware {true};
        bool     scanlineFill {false};       // the payload has been depth-filled
        bool     postfixAaDepthFix {false};  // outlier correction (Sec. IV-D)
        bool     useVisibilityBuffer {true}; // restrict sampling by source geometry identifier
        uint32_t skyAware {0};               // nonzero when the environment is rendered
        // Source visibility test and column search for hole guides. Enabled for the pixel-wise
        // method only; the splatting and iterative baselines keep their published behavior.
        bool occlusionAware {false};
        // Hole mask the pass updates when skyAware is set; used only when holeMaskValid.
        FrameGraphResource holeMask {-1};
        bool               holeMaskValid {false};
    };

    // Copies the payload into two textures for inspection and metrics: the hole flag as a mask
    // and the remaining bits as depth.
    class HoleMaskSnapshotPass final : public PassBase<HoleMaskSnapshotPass>
    {
        friend class PassBase<HoleMaskSnapshotPass>;

    public:
        HoleMaskSnapshotPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        struct Snapshot
        {
            FrameGraphResource mask {-1};  // R8_UNORM, 1 = disocclusion
            FrameGraphResource depth {-1}; // R32_SFLOAT, normalized target depth in [0, 1]
        };
        [[nodiscard]] Snapshot addPass(FrameGraph&, FrameGraphResource payload, vrf::Extent2D);

        struct PipelineDesc
        {};
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc&) { return 0; }

    private:
        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };

    // Copies the write counts of the forward pass into an RGBA8_UNORM texture, min(count, 255)
    // in every color channel, for the write-count captures of supplementary Sec. 5.
    class WriteCountSnapshotPass final : public PassBase<WriteCountSnapshotPass>
    {
        friend class PassBase<WriteCountSnapshotPass>;

    public:
        WriteCountSnapshotPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        [[nodiscard]] FrameGraphResource addPass(FrameGraph&, FrameGraphResource writeCount, vrf::Extent2D);

        struct PipelineDesc
        {};
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc&) { return 0; }

    private:
        [[nodiscard]] vrf::fg::PassPipeline createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };

    // Forward depth projection (Sec. IV-A, supplementary Alg. 1).
    class ComputeWarpForwardPass final : public PassBase<ComputeWarpForwardPass>
    {
        friend class PassBase<ComputeWarpForwardPass>;

    public:
        ComputeWarpForwardPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        [[nodiscard]] ForwardWarpData addPass(FrameGraph&,
                                              FrameGraphBlackboard&,
                                              FrameGraphResource depth,
                                              vrf::Extent2D      warpedExtent,
                                              AtomicVariant      atomicVariant = AtomicVariant::Min,
                                              SplatKernel        splatKernel   = SplatKernel::Single,
                                              bool               writeCount    = false);

        // Push-constant block of the forward pass.
        struct ForwardConstants
        {
            glm::ivec2 warpedTexSize {0, 0};
            int32_t    splatKernel {0};
            int32_t    pad0 {0};
        };

    private:
        struct PipelineDesc
        {
            AtomicVariant atomicVariant {AtomicVariant::Min};
            bool          writeCount {false};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, static_cast<size_t>(d.atomicVariant));
            hashCombine(h, d.writeCount);
            return h;
        }
        // addPass binds by name and createPipeline derives the layout from reflection. Both use
        // this function so that they resolve the same shader variant.
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };

    // Scanline depth filling (Sec. IV-B, supplementary Alg. 2): propagates a depth guide into
    // hole payloads along each row and keeps their hole flag.
    class DepthScanlineFillPass final : public PassBase<DepthScanlineFillPass>
    {
        friend class PassBase<DepthScanlineFillPass>;

    public:
        DepthScanlineFillPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        [[nodiscard]] FrameGraphResource
        addPass(FrameGraph&, FrameGraphBlackboard&, FrameGraphResource holeDepthPayload, vrf::Extent2D warpedExtent);

        struct PipelineDesc
        {};
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc&) { return 0; }

    private:
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader() const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };

    // Backward color reconstruction with outlier correction (Sec. IV-C and IV-D, supplementary
    // Alg. 3).
    class ComputeWarpBackwardPass final : public PassBase<ComputeWarpBackwardPass>
    {
        friend class PassBase<ComputeWarpBackwardPass>;

    public:
        ComputeWarpBackwardPass(vrf::RenderDevice& device, const ShaderCache& shaders) :
            PassBase {device}, m_Shaders {shaders}
        {}

        [[nodiscard]] BackwardWarpData addPass(FrameGraph&,
                                               FrameGraphBlackboard&,
                                               FrameGraphResource color,
                                               FrameGraphResource depth,
                                               FrameGraphResource visibility,
                                               FrameGraphResource holeDepthPayload,
                                               vrf::Extent2D      warpedExtent,
                                               const BackwardWarpSettings&);

    private:
        // Keyword fields only; the tolerances are push constants.
        struct PipelineDesc
        {
            bool depthAware {true};
            bool scanlineFill {false};
            bool postfixAaDepthFix {false};
            bool useVisibilityBuffer {false};
            bool skyHoleMask {false};
        };
        [[nodiscard]] friend std::size_t hashValue(const PipelineDesc& d)
        {
            std::size_t h = 0;
            hashCombine(h, d.depthAware);
            hashCombine(h, d.scanlineFill);
            hashCombine(h, d.postfixAaDepthFix);
            hashCombine(h, d.useVisibilityBuffer);
            hashCombine(h, d.skyHoleMask);
            return h;
        }
        [[nodiscard]] vrf::Expected<vrf::ResolvedShader> resolveShader(const PipelineDesc&) const;
        [[nodiscard]] vrf::fg::PassPipeline              createPipeline(const PipelineDesc&) const;

        const ShaderCache& m_Shaders;
    };
} // namespace pvw
