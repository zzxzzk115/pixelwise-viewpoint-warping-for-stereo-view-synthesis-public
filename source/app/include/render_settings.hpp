/*
 * Render settings shared by every mode, edited by the settings panel and the command line.
 * Fields are grouped by pipeline stage: lighting, shadow, warp, inpaint, disocclusion handling,
 * post-processing, camera, presentation and debug views.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "camera_projection.hpp"

#include <glm/common.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

namespace pvw
{
    // Which views are rendered and which are synthesized (Sec. V).
    enum class WarpMode
    {
        None = 0,          // both eyes rendered directly (ground truth)
        LeftToRight,       // lateral warping: render left, synthesize right
        RightToLeft,       // lateral warping: render right, synthesize left
        CenterToLeftRight, // center warping: render a center view, synthesize both eyes
    };

    // How the target view is synthesized. Every method writes the same warped color buffer with
    // the pull-push alpha encoding (stages/warp.hpp), so the inpainting stage is shared.
    enum class WarpMethod
    {
        Compute = 0, // pixel-wise compute warping (Sec. IV)
        Graphics,    // graphics-based (mesh) warping baseline
        Iterative,   // single-layer iterative depth warping baseline (supplement Sec. 4)
    };
    inline constexpr size_t kWarpMethodCount = 3;

    struct WarpMethodDesc
    {
        const char* id;    // CLI token for --warp-method
        const char* label; // GUI combo entry
        const char* blurb; // GUI tooltip
    };

    inline constexpr WarpMethodDesc kWarpMethods[] = {
        {"compute",
         "Compute (pixel-wise)",
         "Forward depth splat with atomicMin, then a backward per-target-pixel gather.\n"
         "The paper's method."},
        {"graphics",
         "Graphics (adaptive grid)",
         "A displaced grid mesh whose geometry shader marks over-stretched primitives as holes.\n"
         "The graphics-based (mesh) warping baseline. Needs a geometry shader."},
        {"iterative",
         "Iterative depth (single layer)",
         "Bounded fixed-point depth search with axis-aligned motion bounds. Shares color reconstruction and "
         "inpainting."},
    };
    static_assert(std::size(kWarpMethods) == kWarpMethodCount,
                  "kWarpMethods needs one entry per WarpMethod value, in enum order");

    [[nodiscard]] inline const WarpMethodDesc& warpMethodDesc(const WarpMethod method)
    {
        return kWarpMethods[static_cast<size_t>(method)];
    }

    // Write operation of the forward pass. Min is the method. Store replaces the atomic minimum
    // with a plain store to the same address; it exists to time the cost of the atomic instruction
    // and does not resolve visibility, so its image is incorrect.
    enum class AtomicVariant
    {
        Min = 0,
        Store,
    };
    inline constexpr size_t kAtomicVariantCount = 2;

    struct AtomicVariantDesc
    {
        const char* id;    // short identifier
        const char* label; // GUI combo entry
    };

    inline constexpr AtomicVariantDesc kAtomicVariants[] = {
        {"min", "atomicMin (default)"},
        {"store", "plain store (profiling)"},
    };
    static_assert(std::size(kAtomicVariants) == kAtomicVariantCount,
                  "kAtomicVariants needs one entry per AtomicVariant value, in enum order");

    // Footprint of the forward depth projection. Single writes one target texel per source pixel
    // and leaves coverage gaps to depth filling and the backward pass; this is the paper's method.
    // Corner2x2 writes a 2x2 footprint and is the 2x2 depth splatting baseline (Sec. VII,
    // supplement Sec. 4).
    enum class SplatKernel
    {
        Single = 0, // one texel, floor-snapped
        Corner2x2,  // floor and ceil texel on each axis
    };
    inline constexpr size_t kSplatKernelCount = 2;

    struct SplatKernelDesc
    {
        const char* id;    // CLI token for --splat-kernel
        const char* label; // GUI combo entry
    };

    inline constexpr SplatKernelDesc kSplatKernels[] = {
        {"single", "single texel (default)"},
        {"corner2x2", "2x2 floor/ceil corners"},
    };
    static_assert(std::size(kSplatKernels) == kSplatKernelCount,
                  "kSplatKernels needs one entry per SplatKernel value, in enum order");

    // Curve applied by --tone-mapping. The ordinal is the value written to u_Post.toneMapOperator
    // in post_process.slang, so entries may be appended but not reordered.
    enum class ToneMapOperator
    {
        Aces = 0, // Narkowicz 2015 fitted ACES curve (default)
        Reinhard, // Reinhard et al. 2002, per channel: L / (1 + L)
        Gamma,    // L^(1/2.2)
    };
    inline constexpr size_t kToneMapOperatorCount = 3;

    struct ToneMapOperatorDesc
    {
        const char* id;      // CLI token for --tone-map-operator
        const char* label;   // GUI combo entry
        const char* formula; // formula text shown in the GUI tooltip
    };

    inline constexpr ToneMapOperatorDesc kToneMapOperators[] = {
        {"aces", "ACES (Narkowicz 2015)", "fitted ACES curve"},
        {"reinhard", "Reinhard (2002)", "L_d = L / (1 + L), per channel"},
        {"gamma", "gamma 2.2", "L_d = L^(1/2.2), per channel"},
    };
    static_assert(std::size(kToneMapOperators) == kToneMapOperatorCount,
                  "kToneMapOperators needs one entry per ToneMapOperator value, in enum order");

    // Pipeline intermediate shown as an extra viewport panel in debug mode.
    enum class IntermediateView
    {
        None = 0,
        WarpForwardDepth,   // payload of the forward pass, before depth filling
        WarpFilledDepth,    // payload after depth filling; holes show their depth guide
        WarpCorrectedDepth, // depth each pixel was reconstructed with, after outlier correction
        WarpBackward,
        WarpBackwardHoles, // backward-pass output with the disocclusions marked
        PullPushResult,
        WarpWriteCount, // payload updates issued per target pixel by the forward pass
    };

    // One label per IntermediateView, in enum order.
    inline constexpr const char* kIntermediateViews[] = {
        "None",
        "Warp: forward depth/hole",
        "Warp: filled depth",
        "Warp: corrected depth",
        "Warp: backward/raw",
        "Figure: backward + disocclusion",
        "Pull-push: result",
        "Warp: write count",
    };
    inline constexpr size_t kIntermediateViewCount = std::size(kIntermediateViews);
    static_assert(kIntermediateViewCount == static_cast<size_t>(IntermediateView::WarpWriteCount) + 1,
                  "kIntermediateViews needs one label per IntermediateView value, in enum order");

    struct RenderSettings
    {
        struct PointLight
        {
            glm::vec3 position {0.0f, 2.0f, 0.0f};
            glm::vec3 color {1.0f};
            float     intensity {10.0f};
            float     radius {8.0f};
        };

        struct AreaLight
        {
            glm::vec3 position {0.0f, 2.0f, 0.0f};
            float     width {2.0f};
            float     height {2.0f};
            float     rotY {0.0f}; // rotation about Y in turns (1 = 360 degrees)
            float     rotZ {0.0f}; // rotation about Z in turns
            glm::vec3 color {1.0f};
            float     intensity {1.0f};
            bool      twoSided {true};
            bool      visible {true}; // draws the emitter surface; illumination is unaffected
        };

        struct Lighting
        {
            glm::vec3               direction {0.09f, -0.9f, 0.0f};
            glm::vec3               color {1.0f};
            float                   intensity {2.0f}; // 0..32
            bool                    shadows {true};   // directional-light shadow map
            bool                    pointLightsEnabled {false};
            std::vector<PointLight> pointLights;
            bool                    areaLightsEnabled {false};
            std::vector<AreaLight>  areaLights {AreaLight {}};
            // Scale of the area lights' visible surface radiance; their illumination is unchanged.
            // At 1 the surface shows the radiance the LTC term integrates.
            float emitterRadianceScale {0.08f};

            // Distant environment shown where no geometry covers the pixel (--sky).
            struct Environment
            {
                bool        enabled {false};
                std::string mapPath {}; // equirectangular HDR map; empty = analytic sky
                float       intensity {1.0f};
                float       sunAngularRadiusDeg {1.5f};
                float       sunRadiance {12.0f};
                glm::vec3   zenith {0.10f, 0.22f, 0.46f};
                glm::vec3   horizon {0.62f, 0.70f, 0.82f};
                glm::vec3   ground {0.16f, 0.14f, 0.12f};
            } environment;
        } lighting;

        // Orthographic shadow camera of the directional light, in world units. The box is centered
        // on the world origin; the defaults cover the built-in Sponza scene profiles.
        struct Shadow
        {
            float    left {-24.0f};
            float    right {24.0f};
            float    bottom {-24.0f};
            float    top {24.0f};
            float    lightDistance {40.0f};
            float    lightNear {1.0f};
            float    lightFar {60.0f};
            float    depthBias {0.002f};
            uint32_t mapSize {4096};
        } shadow;

        struct Warp
        {
            WarpMode mode {WarpMode::LeftToRight};
            float    offset {0.065f}; // lateral distance between source and target view, meters
            // Time-warping (Sec. V-C): alternate a rendered frame with a depth-based reprojection
            // of the previous one. Independent of `method`. Benchmark mode only.
            bool timeWarp {false};
            // Center warping: backward shift of the center camera along its view direction, as a
            // fraction of (offset / 2) * tan(theta), theta being the eye's outer horizontal
            // half-angle.
            float centerZOffsetFactor {0.5f};
            // Center warping: scale applied to the horizontal tangents of the center frustum. This
            // is the FoV reduction alpha of Sec. V-B and Table I, applied to the tangent where
            // Eq. (10)-(11) scale the angle. The default 1.05 widens the frustum by 5% instead.
            float      centerFovXScale {1.05f};
            float      centerFovYScale {1.0f}; // vertical counterpart; 1 keeps the vertical FoV
            WarpMethod method {WarpMethod::Compute};
            // Compute warping only. Any value other than Min produces an incorrect image; see
            // AtomicVariant.
            AtomicVariant atomicVariant {AtomicVariant::Min};
            // Compute warping only: footprint of the forward pass.
            SplatKernel splatKernel {SplatKernel::Single};
            uint32_t    iterativeSeeds {32};     // iterative warping: stratified seeds, 1..64
            uint32_t    iterativeIterations {8}; // iterative warping: updates per seed, 1..32
            // Source widening s (Sec. V-A, Eq. (6), Table I), 0..1. Widens the source frustum
            // toward the target view so the target's image border is covered by source data.
            // 0 disables it; at 1 the widened edge covers the target's edge at every depth. The
            // source image grows in width to keep the angular resolution, and the original FoV is
            // cropped back out for display. See wider_reference.hpp.
            float widerReferenceScale {0.0f};
            // Simulated head micro-motion applied to the camera every frame; see
            // headset_jitter.hpp.
            bool headsetJitter {false};
            // Graphics warping only: source pixels per grid cell (1..16), and the warped-NDC edge
            // length above which a primitive is treated as a disocclusion.
            uint32_t gridSize {1};
            float    sideLenThreshold {0.01f};
            // Derive sideLenThreshold from the grid cell's rest diagonal (autoSideLenThreshold)
            // instead of using the value above. A fixed NDC length changes meaning with gridSize
            // and render resolution. Passing --side-len-threshold turns this off.
            bool autoSideLen {true};
            // Graphics warping only: divide the grid where the source depth varies instead of
            // using the regular grid (AdaptiveGridPass). gridSize is then the largest cell, and
            // adaptiveGridTolerance, in target pixels, the error up to which a cell is kept whole.
            // The criterion is the depth range of a cell (Didyk et al. 2010), or with
            // adaptiveGridCollinear the collinearity of its pixels (Schollmeyer et al. 2017).
            bool  adaptiveGrid {false};
            float adaptiveGridTolerance {0.5f};
            bool  adaptiveGridCollinear {false};
        } warp;

        struct Inpaint
        {
            bool depthAware {true}; // depth-aware pull-push (Sec. V-D); off = plain pull-push
            // Width N of the N x N neighborhood aggregated when coarsening: 2, 4 or 8.
            uint32_t gridSize {2};
            // Pull-push depth tolerance at the finest level. It doubles per pyramid level up to
            // 0.1 (supplement Table 1).
            float depthThreshold {0.01f};
        } inpaint;

        // Hole and depth-discontinuity handling of the compute warp (Sec. IV-B to IV-D).
        struct Disocclusion
        {
            // Scanline depth filling (Sec. IV-B, supplementary Alg. 2): propagates a depth guide
            // into hole payloads before the backward pass.
            bool depthFilling {true};

            // Geometry-identifier variant of the backward pass (supplement Sec. 1.3): color
            // interpolation and outlier correction only accept samples with the same source
            // geometry identifier.
            bool visibilityBufferWarping {false};

            // Outlier correction (Sec. IV-D, supplementary Alg. 3): a pixel lying behind two
            // agreeing opposing neighbors is sampled with their mean depth.
            bool repairSilhouetteDepth {true};

            // Relative depth tolerances of supplement Eq. (1)-(2), with the values of supplement
            // Table 1.
            float sameSurfaceThreshold {0.05f}; // t_s: an opposing pair lies on one surface
            float silhouetteThreshold {0.01f};  // t_o: the center lies behind the pair
            float colorSampleThreshold {0.1f};  // t_c: a bilinear tap matches the point sample
            bool  pointSampling {false};        // ablation: point-sample color in the backward pass

        } disocclusion;

        struct Post
        {
            // Post-processing of the rendered views: HBAO, SSR, tone mapping and FXAA.
            bool     hbao {true};
            float    hbaoRadius {80.0f};
            float    hbaoBias {0.2f};
            float    hbaoIntensity {4.0f};
            uint32_t hbaoMaxRadiusPixels {256};
            uint32_t hbaoStepCount {4};
            uint32_t hbaoDirectionCount {4};

            bool     ssr {false};
            float    ssrReflectionFactor {1.0f};
            uint32_t ssrMaxSteps {32};
            uint32_t ssrBinaryRefinement {6};
            float    ssrStride {0.1f};
            float    ssrThickness {1.0f};

            bool            toneMapping {false};
            ToneMapOperator toneMapOperator {ToneMapOperator::Aces};
            bool            fxaa {true};
        } post;

        struct Camera
        {
            bool           pinProjection {false}; // use `projection`, not the symmetric frustum
            StereoTangents projection {};
            int            sourceProfile {-1}; // kHeadsetProfiles index the projection came from, or -1
            float          profileIpdM {0.0f}; // that headset's IPD in meters
        } camera;

        struct Presentation
        {
            // FIFO present mode when on, immediate when off. With vsync on the frame rate is capped
            // at the display refresh rate.
            bool vsync {true};
        } presentation;

        struct Debug
        {
            IntermediateView intermediateView {IntermediateView::None};

            // Score the synthesized view against a directly rendered target view and show the
            // result in the Stats panel. This renders the extra view and runs the metric passes,
            // so frame timings taken while it is on include that cost.
            bool     liveMetrics {false};
            uint32_t liveMetricsInterval {30}; // frames between measurements
            // Also write each measurement to the log. Set by --live-metrics, not by the GUI
            // checkbox.
            bool liveMetricsLog {false};
            // With liveMetrics: write the per-pixel FLIP error (magma color map, not restricted
            // to holes) to an "Error map" viewport panel, refreshed with each measurement.
            bool errorMapView {false};
            // Center warping: the metrics and the intermediate views follow the left eye instead
            // of the right.
            bool centerLeftEye {false};
        } debug;
    };

    // NDC length of one grid cell's diagonal before warping. The geometry stage compares a
    // triangle's longest edge with sideLenThreshold, and at rest that edge is the diagonal, so a
    // threshold at or below this value classifies every primitive as a disocclusion. The value
    // depends on gridSize and on the render resolution.
    [[nodiscard]] inline float
    gridCellRestDiagonal(const uint32_t gridSize, const uint32_t width, const uint32_t height)
    {
        // Cell counts match gridCells() in warp_grid.slang and GraphicsWarpPass's index buffer.
        const auto g  = std::max(gridSize, 1u);
        const auto cx = std::max((std::max(width, 1u) + g - 2) / g, 1u);
        const auto cy = std::max((std::max(height, 1u) + g - 2) / g, 1u);
        // NDC spans [-1, 1] on both axes, so one cell edge is 2 / cells.
        const float ex = 2.0f / static_cast<float>(cx);
        const float ey = 2.0f / static_cast<float>(cy);
        return std::sqrt(ex * ex + ey * ey);
    }

    // Stretch, as a multiple of the rest diagonal, above which a grid cell is treated as a
    // disocclusion. Must exceed 1.
    inline constexpr float kSideLenRestMultiple = 1.5f;

    [[nodiscard]] inline float
    autoSideLenThreshold(const uint32_t gridSize, const uint32_t width, const uint32_t height)
    {
        return kSideLenRestMultiple * gridCellRestDiagonal(gridSize, width, height);
    }

    // Device capabilities. The settings panel disables the controls that need a missing one.
    struct RenderCaps
    {
        bool geometryShader {false}; // required by WarpMethod::Graphics
    };
} // namespace pvw
