// Coarsening step of the depth-aware pull-push inpainting: the PULL operation of Sec. V-D and
// supplementary Alg. 4 (supplementary Sec. 1.4). The refinement step, PUSH, is in push.slang.
//
// Pull-push: Gortler, Grzeszczuk, Szeliski, Cohen, "The Lumigraph", SIGGRAPH 1996, Sec. 3.5.
// Depth-aware formulation: Dos Anjos et al., "Metameric inpainting for image warping", IEEE
// TVCG 29(12), 2023. Each output pixel aggregates an N x N footprint of the finer level
// (N = 2, or 4 / 8 with INDEX_COUNT_4 / INDEX_COUNT_8). The depth-aware modes average only the
// valid samples near the farthest depth d_m of the footprint, which favors background color.
//
// Alpha carries depth and validity. Level zero is written by the warp (see warp_backward.slang
// and warp_grid.slang). The output of this shader uses
//   d_m / 2          at least one color contributed (valid)
//   d_m / 2 + 0.5    no color contributed (invalid); d_m is kept as a depth guide
//   -1               sky-guided: d_m = 1 and no color contributed
// The sky pass outputs 0.5 for known sky and -1 otherwise.
// MODE_COMPUTE_FILL_DEPTH_AWARE (compute warping with scanline depth filling) is the
// configuration described in the paper; its level-dependent decoding follows supplementary
// Sec. 1.4. The non-depth-aware modes store 0 for valid and 1 for hole.
import vsh;
import depth_compare;

[VshKeyword("USE_DEPTH_AWARE", "bool", "permute", "global")]
[VshKeyword("USE_COMPUTE_WARPING", "bool", "permute", "global")]
[VshKeyword("ENABLE_DEPTH_SCANLINE_FILL", "bool", "permute", "global")]
[VshKeyword("INDEX_COUNT_4", "bool", "permute", "global")]
[VshKeyword("INDEX_COUNT_8", "bool", "permute", "global")]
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
#ifndef INDEX_COUNT_4
#define INDEX_COUNT_4 0
#endif
#ifndef INDEX_COUNT_8
#define INDEX_COUNT_8 0
#endif

#if INDEX_COUNT_8
#define INDEX_COUNT 8
#elif INDEX_COUNT_4
#define INDEX_COUNT 4
#else
#define INDEX_COUNT 2
#endif

#define TOTAL_COUNT (INDEX_COUNT * INDEX_COUNT)

#define MODE_GRAPHICS_DEPTH_AWARE (USE_DEPTH_AWARE && !USE_COMPUTE_WARPING)
#define MODE_GRAPHICS_NON_DEPTH_AWARE (!USE_DEPTH_AWARE && !USE_COMPUTE_WARPING)
#define MODE_COMPUTE_DEPTH_AWARE_NOFILL (USE_DEPTH_AWARE && USE_COMPUTE_WARPING && !ENABLE_DEPTH_SCANLINE_FILL)
#define MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL (!USE_DEPTH_AWARE && USE_COMPUTE_WARPING && !ENABLE_DEPTH_SCANLINE_FILL)
#define MODE_COMPUTE_FILL (USE_COMPUTE_WARPING && ENABLE_DEPTH_SCANLINE_FILL)
#define MODE_COMPUTE_FILL_DEPTH_AWARE (MODE_COMPUTE_FILL && USE_DEPTH_AWARE)
#define MODE_COMPUTE_FILL_NON_DEPTH_AWARE (MODE_COMPUTE_FILL && !USE_DEPTH_AWARE)
#define MODE_ANY_COMPUTE_DEPTH_AWARE (USE_DEPTH_AWARE && USE_COMPUTE_WARPING)

[[vk::binding(0, 0)]] Texture2D t_Point; // finer level l being coarsened

// Index of the texel, in a level `size` texels wide, that holds the position n / d (in texels of
// that level). A position on a texel border belongs to the texel before it. Point sampling leaves
// the border to the implementation: NVIDIA GPUs take the texel before, Apple GPUs the texel after,
// and at odd level extents the samples fall on borders, so the levels differed between vendors.
int texelAt(int n, int d, int size)
{
    return clamp((n - 1) / d, 0, size - 1);
}

struct PushConstants
{
    int   lod;            // index l of the input level; the shader only tests l == 0
    float depthThreshold; // t_l = min(0.01 * 2^l, 0.1) with the Table 1 values (suppl. Eq. 3)
    uint skyMode;         // 0: single pass, 1: sky pass, 2: finite-depth pass after a sky pass
};
[[vk::push_constant]] PushConstants pc;

// Margin that keeps encoded alpha away from the class boundaries 0.5 and 1.
static const float kAlphaClassEps = 1.0 / 255.0;

// Sample offset i of the footprint in half texels of the input level: -1, +1 for N = 2.
int getOffset(int i) { return 2 * i + 1 - INDEX_COUNT; }

// Depth 1 maps to exactly 0.5, which is still in the valid range.
float encodeValidAlpha(float depth)
{
    return clamp(depth * 0.5, 0.0, 0.5);
}

float encodeInvalidAlpha(float depth)
{
#if MODE_ANY_COMPUTE_DEPTH_AWARE || MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL
    return depth * 0.5 + 0.5;
#else
    return clamp(depth * 0.5 + 0.5, 0.5 + kAlphaClassEps, 1.0 - kAlphaClassEps);
#endif
}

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


struct FSOutput
{
    float4 color : SV_Target0;
};

[shader("fragment")]
FSOutput fragmentMain(VSOutput input)
{
    uint width = 0, height = 0;
    t_Point.GetDimensions(width, height);
    const int2 inSize  = int2(width, height);
    const int2 outSize = max(inSize / 2, int2(1));
    const int2 pixel   = int2(input.clipPos.xy);

#if USE_DEPTH_AWARE
    float maxDepth = 0.0;
#if MODE_COMPUTE_DEPTH_AWARE_NOFILL
    float4 maxDepthColor    = float4(0.0);
    int    nonOneDepthCount = 0;
#endif
#endif

    int    validCount = 0;
    float4 res        = float4(0.0);

    float4 colors[TOTAL_COUNT];

    // Point samples at half-texel offsets of the input level around the output pixel center,
    // clamp-to-edge. The output pixel center lies at (2 p + 1) in / (2 out) input texels, and an
    // offset of k half texels adds k / 2; both are kept as integer fractions for texelAt.
    for (int i = 0; i < INDEX_COUNT; ++i)
    {
        for (int j = 0; j < INDEX_COUNT; ++j)
        {
            const int x = texelAt((2 * pixel.x + 1) * inSize.x + getOffset(i) * outSize.x, 2 * outSize.x, inSize.x);
            const int y = texelAt((2 * pixel.y + 1) * inSize.y + getOffset(j) * outSize.y, 2 * outSize.y, inSize.y);
            colors[(i * INDEX_COUNT) + j] = t_Point.Load(int3(x, y, 0));
        }
    }

    // Sky and finite-depth holes are filled from separate pyramids (supplementary Sec. 1.4, sky
    // propagation). The sky pass averages known sky samples (alpha 0.5) and returns alpha 0.5,
    // or -1 when the footprint has none. The finite-depth pass turns known sky and sky-guided
    // holes into unknown holes (zero color, alpha 1) so that they contribute no color.
    if (pc.skyMode == 1u)
    {
        float3 sky = float3(0.0);
        int count = 0;
        for (int i = 0; i < TOTAL_COUNT; ++i)
            if (colors[i].a == 0.5)
            {
                sky += colors[i].rgb;
                ++count;
            }
        FSOutput o;
        o.color = count > 0 ? float4(sky / float(count), 0.5) : float4(0.0, 0.0, 0.0, -1.0);
        return o;
    }
    if (pc.skyMode == 2u)
        for (int i = 0; i < TOTAL_COUNT; ++i)
            if (colors[i].a == 0.5 || colors[i].a < 0.0)
                colors[i] = float4(0.0, 0.0, 0.0, 1.0);

    // Validity per sample. MODE_COMPUTE_FILL_DEPTH_AWARE also classifies alpha > 0.999 as
    // valid; such samples decode to depth 0 below.
    bool valid[TOTAL_COUNT];
    for (int i = 0; i < TOTAL_COUNT; ++i)
    {
#if USE_DEPTH_AWARE
#if MODE_COMPUTE_FILL_DEPTH_AWARE
        valid[i] = (colors[i].a >= 0.0 && colors[i].a <= 0.5) || colors[i].a > 0.999;
#else
        valid[i] = colors[i].a >= 0.0 && colors[i].a <= 0.5;
#endif
#else
#if MODE_COMPUTE_FILL_NON_DEPTH_AWARE
        valid[i] = colors[i].a == 0.0;
#else
        valid[i] = colors[i].a < 1.0;
#endif
#endif
    }

#if USE_DEPTH_AWARE
    // Depth per sample, including the depth guides of invalid samples. With scanline depth
    // filling the decoding d(a, l) of supplementary Sec. 1.4 applies: 0 for a > 0.999, 2a for
    // valid samples, a for level-zero holes and 2 (a - 0.5) for invalid samples at l > 0.
    float depths[TOTAL_COUNT];
    for (int i = 0; i < TOTAL_COUNT; ++i)
    {
#if MODE_COMPUTE_FILL_DEPTH_AWARE
        depths[i] = colors[i].a > 0.999 ?
                        0.0 :
                        (valid[i] ? colors[i].a * 2 : (pc.lod == 0 ? colors[i].a : (colors[i].a - 0.5) * 2));
#else
        depths[i] = valid[i] ? colors[i].a * 2 : (colors[i].a - 0.5) * 2;
#endif
        if (colors[i].a < 0.0)
            depths[i] = 1.0; // sky-guided hole
#if MODE_COMPUTE_DEPTH_AWARE_NOFILL
        nonOneDepthCount += (depths[i] < 1.0 || valid[i]) ? 1 : 0;
#endif
    }

    for (int i = 0; i < TOTAL_COUNT; ++i)
    {
        // Alg. 4, step 2: d_m is the largest sample depth. A depth of 1 counts only for a valid
        // sample or a sky-guided hole, not for an invalid sample without a depth guide.
        if (depths[i] > maxDepth && (depths[i] < 1.0 || valid[i] || colors[i].a < 0.0))
        {
            maxDepth = depths[i];
#if MODE_COMPUTE_DEPTH_AWARE_NOFILL
            maxDepthColor = colors[i];
#endif
        }
    }

#endif

    for (int i = 0; i < TOTAL_COUNT; ++i)
    {
        // Alg. 4, step 3: a valid color contributes when d_m - d_i <= t_l (1 - d_m) + eps
        // (supplementary Eq. 3). Samples in front of the background depth are left out, so
        // foreground color does not spread into the hole.
#if MODE_GRAPHICS_DEPTH_AWARE || MODE_COMPUTE_FILL_DEPTH_AWARE || MODE_COMPUTE_DEPTH_AWARE_NOFILL
        if (valid[i] && !depthViewSeparated(depths[i], maxDepth, pc.depthThreshold))
#else
        if (valid[i])
#endif
        {
            validCount++;
            res += colors[i];
        }
    }

    if (validCount > 0)
    {
        res /= validCount;
    }

    // Alg. 4, steps 4-8: encode d_m and the classification in alpha.
#if USE_DEPTH_AWARE
#if MODE_COMPUTE_DEPTH_AWARE_NOFILL
    // Without scanline depth filling the output takes the color of the farthest sample unless
    // every sample contributed, and is valid only when every sample has a depth.
    if (validCount == TOTAL_COUNT)
    {
        res.a = encodeValidAlpha(maxDepth); // all valid
    }
    else if (validCount == 0)
    {
        if (nonOneDepthCount == TOTAL_COUNT)
        {
            res.a   = encodeValidAlpha(maxDepth); // no valid, all with depth
            res.rgb = maxDepthColor.rgb;
        }
        else if (nonOneDepthCount > 0)
        {
            res.a   = encodeInvalidAlpha(maxDepth); // no valid, some depth
            res.rgb = maxDepthColor.rgb;
        }
        else
        {
            res.a = 1.0; // hole
        }
    }
    else
    {
        if (nonOneDepthCount == TOTAL_COUNT)
        {
            res.a   = encodeValidAlpha(maxDepth);
            res.rgb = maxDepthColor.rgb;
        }
        else
        {
            res.a   = encodeInvalidAlpha(maxDepth);
            res.rgb = maxDepthColor.rgb;
        }
    }
#elif MODE_COMPUTE_FILL_DEPTH_AWARE
    // Eq. (12): a = d_m / 2 when valid, d_m / 2 + 0.5 otherwise.
    res.a = (maxDepth / 2.0) + (validCount == 0 ? 0.5 : 0.0);
#else
    res.a = validCount == 0 ? encodeInvalidAlpha(maxDepth) : encodeValidAlpha(maxDepth);
#endif
#else
    res.a = validCount == 0 ? 1.0 : 0.0;
#endif

    FSOutput o;
#if USE_DEPTH_AWARE
    // A footprint at depth 1 without any contributing color stays a sky-guided hole, so that
    // coarser levels keep that classification.
    if (maxDepth == 1.0 && validCount == 0)
        res.a = -1.0;

    // A footprint without a contributing color still carries a color: the mean of its samples
    // that hold one, at any depth, or else the mean of the colors its samples without one carry
    // up from finer levels. The push step replaces such a texel by the coarser level, so the
    // carried color is read only at the coarsest level, which nothing refines. That level must
    // hold a color: every hole whose footprints have none up to the top takes its color from
    // it, and without one these holes would stay black.
    if (validCount == 0)
    {
        float3 colorSum   = float3(0.0);
        int    colorCount = 0;
        float3 carriedSum   = float3(0.0);
        int    carriedCount = 0;
        for (int i = 0; i < TOTAL_COUNT; ++i)
        {
            const float a = colors[i].a;
            if (a >= 0.0 && a <= 0.5)
            {
                colorSum += colors[i].rgb;
                ++colorCount;
            }
            else if (pc.lod > 0 && (a < 0.0 || (a > 0.5 && a < 0.999)))
            {
                carriedSum += colors[i].rgb;
                ++carriedCount;
            }
        }
        const bool hasColor = colorCount > 0 || carriedCount > 0;
        const float3 color = colorCount > 0 ? colorSum / float(colorCount) :
                             (carriedCount > 0 ? carriedSum / float(carriedCount) : float3(0.0));
#if !MODE_COMPUTE_DEPTH_AWARE_NOFILL
        res.rgb = color;
#endif
        // Output extent max(w / 2, 1) x max(h / 2, 1): 1 x 1 is the coarsest level.
        const bool noColor = res.a > 0.5 || res.a < 0.0;
        if (hasColor && noColor && width / 2 <= 1 && height / 2 <= 1)
            res = float4(color, encodeValidAlpha(maxDepth));
    }
#endif
    o.color = res;
    return o;
}
