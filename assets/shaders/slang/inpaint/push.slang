// Refinement step of the depth-aware pull-push inpainting: the PUSH operation of Sec. V-D and
// supplementary Alg. 4 (supplementary Sec. 1.4). It fills a finer level from the next coarser
// one. The coarsening step, PULL, is in pull.slang.
//
// Pull-push: Gortler, Grzeszczuk, Szeliski, Cohen, "The Lumigraph", SIGGRAPH 1996, Sec. 3.5.
// Depth-aware formulation: Dos Anjos et al., "Metameric inpainting for image warping", IEEE
// TVCG 29(12), 2023.
//
// A pixel that requires filling takes its color and alpha from the coarser level; every other
// pixel is retained. Alpha carries depth and validity as described in pull.slang: [0, 0.5] is
// valid, (0.5, 1) invalid with a depth guide, 1 an unknown hole, -1 a sky-guided hole, which is
// filled only from known sky (alpha 0.5). Each pyramid level is a separate texture.
//
// The fragment entry point refines any level. The compute entry point refines level zero in
// place for the compute warp.

import vsh;
import depth_compare;

[VshKeyword("USE_DEPTH_AWARE", "bool", "permute", "global")]
[VshKeyword("USE_COMPUTE_WARPING", "bool", "permute", "global")]
[VshKeyword("ENABLE_DEPTH_SCANLINE_FILL", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef USE_DEPTH_AWARE
#define USE_DEPTH_AWARE 0
#endif
#ifndef USE_COMPUTE_WARPING
#define USE_COMPUTE_WARPING 0
#endif
#ifndef ENABLE_DEPTH_SCANLINE_FILL
#define ENABLE_DEPTH_SCANLINE_FILL 0
#endif

#define MODE_GRAPHICS_DEPTH_AWARE (USE_DEPTH_AWARE && !USE_COMPUTE_WARPING)
#define MODE_GRAPHICS_NON_DEPTH_AWARE (!USE_DEPTH_AWARE && !USE_COMPUTE_WARPING)
#define MODE_COMPUTE_DEPTH_AWARE_NOFILL (USE_DEPTH_AWARE && USE_COMPUTE_WARPING && !ENABLE_DEPTH_SCANLINE_FILL)
#define MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL (!USE_DEPTH_AWARE && USE_COMPUTE_WARPING && !ENABLE_DEPTH_SCANLINE_FILL)
#define MODE_COMPUTE_FILL (USE_COMPUTE_WARPING && ENABLE_DEPTH_SCANLINE_FILL)
#define MODE_COMPUTE_FILL_DEPTH_AWARE (MODE_COMPUTE_FILL && USE_DEPTH_AWARE)
#define MODE_COMPUTE_FILL_NON_DEPTH_AWARE (MODE_COMPUTE_FILL && !USE_DEPTH_AWARE)

[[vk::binding(0, 0)]] Texture2D t_Cur;  // level being refined
[[vk::binding(1, 0)]] Texture2D t_Next; // next coarser level
[[vk::binding(3, 0)]] SamplerState s_Linear;

// Index of the texel, in a level `size` texels wide, that holds the position n / d (in texels of
// that level). A position on a texel border belongs to the texel before it. Point sampling leaves
// the border to the implementation: NVIDIA GPUs take the texel before, Apple GPUs the texel after,
// and at odd level extents the samples fall on borders, so the levels differed between vendors.
int texelAt(int n, int d, int size)
{
    return clamp((n - 1) / d, 0, size - 1);
}

// The texel of the coarser level under the center of fine pixel p: (2 p + 1) coarse / (2 fine).
int2 coarseTexel(int2 p, int2 fine, int2 coarse)
{
    return int2(texelAt((2 * p.x + 1) * coarse.x, 2 * fine.x, coarse.x),
                texelAt((2 * p.y + 1) * coarse.y, 2 * fine.y, coarse.y));
}

struct PushConstants
{
    int   lod;            // index of the level being refined; the shader only tests lod == 0
    float depthThreshold; // relative depth tolerance of this level
    uint skyMode;         // 0: single pass, 1: sky pass, 2: finite-depth pass after a sky pass
};
[[vk::push_constant]] PushConstants pc;

// Alpha classes and depth decoding used when scanline depth filling is off.
bool isHole(float a) { return a >= 0.999; }
bool isInvalid(float a) { return a > 0.5 && a < 0.999; }
bool isValid(float a) { return a >= 0.0 && a <= 0.5; }

float decodeDepth(float a)
{
    if (isValid(a))
        return a * 2.0;
    if (isInvalid(a))
        return (a - 0.5) * 2.0;
    return 1.0;
}

float encodeDepth(float depth) { return clamp(depth * 0.5, 0.0, 0.999); }

struct VSOutput
{
    float4 clipPos : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint vertexId: SV_VertexID)
{
    VSOutput o;
    // Fullscreen triangle. Clip space is Y-up and texture v grows downward, so v is flipped.
    const float2 corner = float2((vertexId << 1) & 2, vertexId & 2);
    o.clipPos           = float4(corner * 2.0 - 1.0, 0.0, 1.0);
    o.uv                = float2(corner.x, 1.0 - corner.y);
    return o;
}

// Result of refining one pixel. wrote is false when the pixel is retained, which lets the
// in-place compute entry point skip the store.
struct RefineOut
{
    float4 color;
    bool   wrote;
};

// Fill criterion on the fine-level alpha (Alg. 4, step 10). With compute warping and scanline
// depth filling a pixel is filled when alpha > 0.5 or alpha == 0 (supplementary Sec. 1.4).
bool refineNeedsCoarse(float alpha)
{
#if USE_DEPTH_AWARE
    if (alpha < 0.0)
        return true;
#endif
#if MODE_COMPUTE_DEPTH_AWARE_NOFILL
    return !isValid(alpha);
#elif MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL
    return alpha == 1.0;
#elif MODE_COMPUTE_FILL_DEPTH_AWARE
    return alpha > 0.5 || alpha == 0.0;
#elif MODE_COMPUTE_FILL_NON_DEPTH_AWARE
    return alpha > 0.0;
#elif MODE_GRAPHICS_DEPTH_AWARE
    return alpha > 0.5;
#else
    return alpha == 1.0;
#endif
}

// Alg. 4, steps 9-14 for one pixel. current is the fine-level pixel, next the point-sampled and
// nextLinear the filtered coarse-level sample. Shared by both entry points.
RefineOut refineTexel(float4 current, float4 next, float4 nextLinear)
{
    RefineOut o;
    o.color = current;
    o.wrote = false;
    // Sky pass: at level zero only sky-guided holes are updated. Finite-depth pass: sky-guided
    // holes are retained at every level and known sky at level zero.
    if ((pc.skyMode == 1u && pc.lod == 0 && current.a >= 0.0) ||
        (pc.skyMode == 2u && (current.a < 0.0 || (pc.lod == 0 && current.a == 0.5))))
        return o;
#if USE_DEPTH_AWARE
    if (current.a < 0.0)
    {
        // Sky-guided hole: nextLinear comes from sampleSkyCoarse and holds known sky only, or
        // alpha -1 when the coarse footprint has none, in which case the hole stays unresolved.
        if (nextLinear.a == 0.5)
        {
            o.color = nextLinear;
            o.wrote = true;
        }
        return o;
    }
#endif
#if MODE_COMPUTE_DEPTH_AWARE_NOFILL
    // Without scanline depth filling: a hole is always filled, an invalid pixel only when the
    // coarse depth lies behind it by more than the tolerance.
    if (isHole(current.a))
    {
        o.color = float4(nextLinear.rgb, next.a);
        o.wrote = true;
        return o;
    }
    if (isInvalid(current.a))
    {
        const float depth     = decodeDepth(current.a);
        const float nextDepth = decodeDepth(next.a);
        if (depthViewSeparated(depth, nextDepth, pc.depthThreshold))
        {
            o.color = float4(nextLinear.rgb, encodeDepth(nextDepth));
            o.wrote = true;
        }
        return o;
    }
    return o;
#elif MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL
    if (current.a == 1.0)
    {
        o.color = nextLinear;
        o.wrote = true;
    }
    return o;
#else
    // Graphics-based warping, or compute warping with scanline depth filling. Color is
    // point-sampled when refining level zero and filtered by sampleCoarse otherwise; alpha is
    // point-sampled.
    const bool needsFill = refineNeedsCoarse(current.a);
    const float3 fillRgb = pc.lod == 0 ? next.rgb : nextLinear.rgb;
    if (needsFill)
    {
        o.color = float4(fillRgb, next.a);
        o.wrote = true;
    }
    return o;
#endif
}

// Bilinear sample of the coarse level restricted to known sky (alpha 0.5). The weights are
// renormalized when their sum exceeds 1e-6; otherwise the result is alpha -1 (no sky).
float4 sampleSkyCoarse(float2 uv)
{
    uint width, height;
    t_Next.GetDimensions(width, height);
    const int2 size = int2(width, height);
    const float2 pos = uv * float2(size) - 0.5;
    const int2 base = int2(floor(pos));
    const float2 f = frac(pos);
    float3 sum = float3(0.0);
    float weight = 0.0;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
        {
            const float4 tap = t_Next.Load(int3(clamp(base + int2(x,y), int2(0), size - 1), 0));
            const float w = (x == 0 ? 1.0-f.x : f.x) * (y == 0 ? 1.0-f.y : f.y);
            if (tap.a == 0.5)
            {
                sum += tap.rgb * w;
                weight += w;
            }
        }
    return weight > 1e-6 ? float4(sum / weight, 0.5) : float4(0.0, 0.0, 0.0, -1.0);
}

// Filtered sample of the coarse level for a pixel that is filled. An invalid pixel carries the
// depth guide d_m of its footprint (pull.slang). A coarse texel that lies in front of this
// guide by more than the tolerance (supplementary Eq. 3) belongs to an occluder; plain
// bilinear filtering would blend its color into the hole along the silhouette. Such taps are
// left out and the remaining weights renormalized. Where every tap is left out, the taps that
// hold a color are filtered without the restriction; a single point-sampled texel would repeat
// over the footprint and leave blocks in the filled region. A pixel without a depth guide, or a
// coarse texel without a color, is filtered without the restriction.
float4 sampleCoarse(float2 uv, float4 current, float4 next)
{
#if USE_DEPTH_AWARE
    if (isInvalid(current.a) && isValid(next.a))
    {
        uint width, height;
        t_Next.GetDimensions(width, height);
        const int2   size       = int2(width, height);
        const float2 pos        = uv * float2(size) - 0.5;
        const int2   base       = int2(floor(pos));
        const float2 f          = frac(pos);
        const float  guideDepth = decodeDepth(current.a);
        float3 sum      = float3(0.0);
        float  weight   = 0.0;
        float3 anySum    = float3(0.0);
        float  anyWeight = 0.0;
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x)
            {
                const float4 tap = t_Next.Load(int3(clamp(base + int2(x, y), int2(0), size - 1), 0));
                const float  w   = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);
                if (!isValid(tap.a))
                    continue;
                anySum += tap.rgb * w;
                anyWeight += w;
                if (!depthViewSeparated(decodeDepth(tap.a), guideDepth, pc.depthThreshold))
                {
                    sum += tap.rgb * w;
                    weight += w;
                }
            }
        if (weight > 1e-6)
            return float4(sum / weight, next.a);
        return anyWeight > 1e-6 ? float4(anySum / anyWeight, next.a) : next;
    }
#endif
    return t_Next.SampleLevel(s_Linear, uv, 0.0);
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    uint fineWidth = 0, fineHeight = 0, coarseWidth = 0, coarseHeight = 0;
    t_Cur.GetDimensions(fineWidth, fineHeight);
    t_Next.GetDimensions(coarseWidth, coarseHeight);
    const int2   pixel      = int2(input.clipPos.xy);
    const float4 current    = t_Cur.Load(int3(pixel, 0));
    const float4 next       = t_Next.Load(int3(coarseTexel(pixel, int2(fineWidth, fineHeight),
                                                           int2(coarseWidth, coarseHeight)), 0));
    const float4 nextLinear = current.a < 0.0 ? sampleSkyCoarse(input.uv) : sampleCoarse(input.uv, current, next);
    return refineTexel(current, next, nextLinear).color;
}

// Level-zero refinement for the compute warp. The warped image is updated in place and only
// the filled pixels are stored. The graphics-based warp uses the fragment entry point instead.
[[vk::binding(5, 0)]] [format("rgba16f")] RWTexture2D<float4> u_Inplace; // level 0, in place

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    uint width = 0, height = 0;
    u_Inplace.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;
    const float2 uv        = (float2(tid.xy) + 0.5) / float2(width, height);
    const float4 current    = u_Inplace[tid.xy];
    uint coarseWidth = 0, coarseHeight = 0;
    t_Next.GetDimensions(coarseWidth, coarseHeight);
    const float4 next       = t_Next.Load(int3(coarseTexel(int2(tid.xy), int2(width, height),
                                                           int2(coarseWidth, coarseHeight)), 0));
    const float4 nextLinear = current.a < 0.0 ? sampleSkyCoarse(uv) : sampleCoarse(uv, current, next);
    const RefineOut r = refineTexel(current, next, nextLinear);
    if (r.wrote)
        u_Inplace[tid.xy] = r.color;
}
