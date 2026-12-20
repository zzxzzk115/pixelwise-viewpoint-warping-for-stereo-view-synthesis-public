// Backward color reconstruction (Sec. IV-C and IV-D, supplementary Alg. 3).
//
// Each valid target pixel is projected back into the source view through B = M_A * M_B^-1
// (Eq. 3) using its payload depth, and the source color is sampled there. Bilinear samples whose
// depth is incompatible with the source point sample are discarded and the remaining weights
// renormalized. With POSTFIX_AA_DEPTH_FIX the depth is first corrected from the 3x3 payload
// neighborhood (outlier correction, Sec. IV-D); the payload buffer itself is not modified.
//
// Output alpha with USE_DEPTH_AWARE (level-zero encoding of supplementary Sec. 1.4), d being the
// normalized target depth:
//   d / 2   valid pixel at finite depth, in [0, 0.5)
//   0.5     known sky
//   -1      sky-guided hole
//   d       hole carrying a depth guide (ENABLE_DEPTH_SCANLINE_FILL)
//   1       unknown hole, or source sample out of bounds
// Without USE_DEPTH_AWARE valid pixels store 0 and holes store 1, or the depth guide when
// ENABLE_DEPTH_SCANLINE_FILL is set.
//
// Tolerances (supplementary Eq. 1 and Table 1): depthSimilarityThreshold is t_s,
// depthDisparityThreshold4PostFix is t_o, depthDisparityThreshold4SamplingColor is t_c.
//
// VB_WARP selects the geometry-based variant of supplementary Sec. 1.3, which compares geometry
// identifiers instead of depths. SKY_HOLE_MASK additionally maintains a hole mask texture.
import vsh;
import depth_compare;

[VshKeyword("USE_DEPTH_AWARE", "bool", "permute", "global")]
[VshKeyword("ENABLE_DEPTH_SCANLINE_FILL", "bool", "permute", "global")]
[VshKeyword("POSTFIX_AA_DEPTH_FIX", "bool", "permute", "global")]
[VshKeyword("VB_WARP", "bool", "permute", "global")]
[VshKeyword("SKY_HOLE_MASK", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef USE_DEPTH_AWARE
#define USE_DEPTH_AWARE 0
#endif
#ifndef ENABLE_DEPTH_SCANLINE_FILL
#define ENABLE_DEPTH_SCANLINE_FILL 0
#endif
#ifndef POSTFIX_AA_DEPTH_FIX
#define POSTFIX_AA_DEPTH_FIX 0
#endif
#ifndef VB_WARP
#define VB_WARP 0
#endif
#ifndef SKY_HOLE_MASK
#define SKY_HOLE_MASK 0
#endif

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;
static const float kDepth31Max  = 2147483647.0; // 0x7FFFFFFF

struct WarpBlock
{
    float4x4 forward;
    float4x4 backward;
};
[[vk::binding(0, 0)]] ConstantBuffer<WarpBlock> u_Warp;

[[vk::binding(0, 1)]] Texture2D t_Color;
[[vk::binding(1, 1)]] Texture2D t_Depth;
[[vk::binding(2, 1)]] SamplerState s_Linear;
[[vk::binding(3, 1)]] [format("rgba16f")] RWTexture2D<float4> t_WarpedColor;
[[vk::binding(4, 1)]] StructuredBuffer<uint> s_HoleDepth;
[[vk::binding(7, 1)]] Texture2D<uint> t_SourceVisibility;
#if SKY_HOLE_MASK
[[vk::binding(9, 1)]] [format("r8")] RWTexture2D<float> t_HoleMask;
#endif

// Records a hole in the mask (1 = hole). Pixels that are valid in the payload can still become
// holes in this pass when their source sample is unavailable.
void markHole(int2 coords)
{
#if SKY_HOLE_MASK
    t_HoleMask[coords] = 1.0;
#endif
}

struct PushConstants
{
    float depthSimilarityThreshold;              // t_s, same-surface tolerance
    float depthDisparityThreshold4PostFix;       // t_o, outlier tolerance
    float depthDisparityThreshold4SamplingColor; // t_c, color filtering tolerance
    uint  skyAware;      // non-zero: reconstruct sky-guided holes from source sky
    uint pointSampling; // non-zero: point-sample finite depths (ablation, supplementary Sec. 3)
    uint occlusionAware; // non-zero: source visibility test and column search for hole guides
};
[[vk::push_constant]] PushConstants pc;

// Payloads of the work group's pixels with a one-pixel border, for the outlier correction.
groupshared uint g_Tile[kWorkGroupSizeY + 2][kWorkGroupSizeX + 2];

uint payloadLoad(uint idx)
{
    return s_HoleDepth[idx];
}

void colorStore(int2 coord, float4 c)
{
    t_WarpedColor[coord] = c;
}

bool isHole(uint p) { return (p & 0x80000000u) != 0u; }

float decodeDepth01(uint p) { return float(p & 0x7FFFFFFFu) / kDepth31Max; }

static const uint kSkyGeometryId = 0u;

// Geometry identifier of a source pixel, 0 for sky. The bound texture is either the visibility
// buffer (RG32_UINT, .r = geometry ID + 1, .g = primitive ID) or, when VB_WARP is off, the
// G-buffer's R32_UINT channel. Only .r is read, which is valid for both formats.
uint geometryIdAt(int2 coord, int2 texSize)
{
    return t_SourceVisibility.Load(int3(clamp(coord, int2(0, 0), texSize - int2(1, 1)), 0));
}

// A farther guide is searched over at most height / kGuideSearchFraction rows above and below.
static const int kGuideSearchFraction = 64;

// Depth guide of a hole pixel after a search along its column. Depth filling assigns the guide
// row by row, from the valid pixel next to the hole on the far side. Where that pixel belongs to
// a surface that ends at the hole, for example the tip of a thin object or a part of the
// occluder's own silhouette, the guide is the depth of that surface and the inpainting spreads
// its color into the hole. The rows above or below often carry the guide of the surface behind
// it. The search follows the holes in both vertical directions for as long as their guides agree
// with the guide of this pixel (Eq. (1), t = t_c). It adopts the first guide that lies behind
// them across a depth step, and ends at a nearer guide, at a guide that has drifted away without
// a step, as on a floor, and at any pixel that is not a hole with a finite guide.
uint columnGuide(int2 coords, int2 size, uint payload)
{
    const float t      = pc.depthDisparityThreshold4SamplingColor;
    const float own    = decodeDepth01(payload);
    const int   reach  = max(size.y / kGuideSearchFraction, 1);
    uint        result = payload;
    for (int direction = -1; direction <= 1; direction += 2)
    {
        float previous = own;
        for (int step = 1; step <= reach; ++step)
        {
            const int y = coords.y + direction * step;
            if (y < 0 || y >= size.y)
                break;
            const uint q = payloadLoad(uint(y) * uint(size.x) + uint(coords.x));
            if (!isHole(q) || q >= 0xfffffffeu)
                break;
            const float depth = decodeDepth01(q);
            if (depthViewSameSurface(depth, own, t))
            {
                previous = depth;
                continue;
            }
            if (depthViewSeparated(previous, depth, t))
                result = max(result, q);
            break;
        }
    }
    return result;
}

// The row search reaches this many times as far as the column search: a disocclusion is as wide
// as the parallax between its surfaces, and is usually wider than it is tall.
static const int kRowSearchScale = 4;

// Where a point of the target pixel at a given depth lands in the source: its texel and its
// depth there. False when the homogeneous division fails or the texel is outside the source.
bool projectToSource(int2 coords, int2 warpedTexSize, int2 texSize, float depth01,
                     out int2 sourceCoord, out float sourceZ)
{
    const float nx = (2.0 * (float(coords.x) + 0.5)) / float(warpedTexSize.x) - 1.0;
    const float ny = 1.0 - (2.0 * (float(coords.y) + 0.5)) / float(warpedTexSize.y);
    float4 ndc = mul(u_Warp.backward, float4(nx, ny, depth01, 1.0));
    sourceCoord = int2(0, 0);
    sourceZ     = 1.0;
    if (abs(ndc.w) < 1e-8)
        return false;
    ndc /= ndc.w;
    sourceCoord = int2(int(((ndc.x + 1.0) * 0.5) * float(texSize.x)),
                       int(((1.0 - ndc.y) * 0.5) * float(texSize.y)));
    sourceZ = ndc.z;
    return all(sourceCoord >= 0) && all(sourceCoord < texSize);
}

// Whether the source view contradicts the depth guide of a hole pixel. A surface at the guide's
// depth would appear in the source where the pixel back-projects; when the source shows a surface
// behind that point there (Eq. (1), t = t_c), it would have seen the guide's surface, so that
// surface does not reach the pixel: the guide came from the tip of a thin object or from the
// occluder's own silhouette. A guide whose back-projection leaves the source cannot be tested and
// counts as contradicted.
bool guideContradicted(int2 coords, int2 warpedTexSize, int2 texSize, uint payload)
{
    int2  sourceCoord;
    float sourceZ;
    if (!projectToSource(coords, warpedTexSize, texSize, decodeDepth01(payload), sourceCoord, sourceZ))
        return true;
    return depthViewSeparated(sourceZ, t_Depth.Load(int3(sourceCoord, 0)).r,
                              pc.depthDisparityThreshold4SamplingColor);
}

// A candidate guide is the depth of a surface where it borders the hole. The surface may recede
// behind the occluder, as a rounded head does, so it is tested up to this many steps of t_c
// (relative view distance) behind that depth.
static const int kRecedeSteps = 1;

// Whether the source supports a candidate guide that lies behind the row guide. The candidate's
// point, or the point of its surface receding by up to kRecedeSteps * t_c, must not be
// contradicted: the source shows it, or a surface in front of it. When an occluder hides it, the
// source shows what lies behind the occluder just past its edge, in the direction in which nearer
// points move between the views (that of the row guide's point from the candidate's). A surface
// that continues behind the occluder appears there at about the candidate's depth (within
// (kRecedeSteps + 1) * t_c); one that ends before it, as the top of a head does below a curtain,
// leaves the farther surface there, and the candidate is refused. Where the edge lies beyond the
// row search's reach or outside the source, the candidate is kept.
bool candidateSupported(int2 coords, int2 warpedTexSize, int2 texSize, uint candidate, uint payload)
{
    const float t = pc.depthDisparityThreshold4SamplingColor;
    const float d = decodeDepth01(candidate);
    for (int i = 0; i <= kRecedeSteps; ++i)
    {
        // 1 - d is about proportional to 1 / view distance (depth_compare.slang).
        const float receded = 1.0 - (1.0 - d) / (1.0 + float(i) * t);
        int2  sourceCoord;
        float sourceZ;
        if (!projectToSource(coords, warpedTexSize, texSize, receded, sourceCoord, sourceZ))
            continue;
        const float shown = t_Depth.Load(int3(sourceCoord, 0)).r;
        if (depthViewSeparated(sourceZ, shown, t))
            continue;
        if (!depthViewSeparated(shown, sourceZ, t))
            return true;

        // Hidden behind an occluder: look past its edge.
        int2  nearCoord;
        float nearZ;
        if (!projectToSource(coords, warpedTexSize, texSize, decodeDepth01(payload), nearCoord, nearZ))
            return true;
        const float2 delta = float2(nearCoord - sourceCoord);
        const float  len   = length(delta);
        if (len < 0.5)
            return true;
        const float2 dir   = delta / len;
        const int    reach = max(texSize.x / kGuideSearchFraction, 1) * kRowSearchScale;
        for (int step = 1; step <= reach; ++step)
        {
            const int2 c = int2(floor(float2(sourceCoord) + 0.5 + dir * float(step)));
            if (any(c < 0) || any(c >= texSize))
                return true;
            const float behind = t_Depth.Load(int3(c, 0)).r;
            if (depthViewSeparated(behind, sourceZ, t))
                continue;
            return !depthViewSeparated(sourceZ, behind, t * float(kRecedeSteps + 1));
        }
        return true;
    }
    return false;
}

// Depth guide of a hole pixel that the source view does not contradict. The row guide is kept
// where the source allows it. Otherwise the candidates are the farther guide of the column search
// and the depths of the valid pixels that end the run of holes in the four directions (above and
// below within the reach of the column search, left and right within kRowSearchScale times it);
// the nearest of them behind the row guide that the source supports (candidateSupported) is
// taken. A disocclusion can hold more than one surface, such as a head behind a curl of hair and
// the curtain behind the head. When the source supports no candidate, the column search decides
// as before.
uint consistentGuide(int2 coords, int2 warpedTexSize, int2 texSize, uint payload)
{
    if (!guideContradicted(coords, warpedTexSize, texSize, payload))
        return payload;
    const uint fallback = columnGuide(coords, warpedTexSize, payload);
    uint candidates[5] = {fallback, payload, payload, payload, payload};
    const int2 steps[4] = {int2(0, -1), int2(0, 1), int2(-1, 0), int2(1, 0)};
    for (int side = 0; side < 4; ++side)
    {
        const int reach = max((side < 2 ? warpedTexSize.y : warpedTexSize.x) / kGuideSearchFraction, 1) *
                          (side < 2 ? 1 : kRowSearchScale);
        for (int step = 1; step <= reach; ++step)
        {
            const int2 c = coords + steps[side] * step;
            if (any(c < 0) || any(c >= warpedTexSize))
                break;
            const uint q = payloadLoad(uint(c.y) * uint(warpedTexSize.x) + uint(c.x));
            if (!isHole(q))
            {
                // Sky ends the search without a candidate: its guide is the sky lookup's.
                if (q < 0x7FFFFFFFu)
                    candidates[1 + side] = 0x80000000u | q;
                break;
            }
            if (q >= 0xfffffffeu)
                break;
        }
    }
    uint best = 0xffffffffu;
    for (int i = 0; i < 5; ++i)
    {
        const uint c = candidates[i];
        if (c > payload && c < best && candidateSupported(coords, warpedTexSize, texSize, c, payload))
            best = c;
    }
    return best != 0xffffffffu ? best : fallback;
}

// Sky lookup for a hole (supplementary Sec. 1.3, skybox handling): back-projects the target
// pixel at depth 1 and point-samples the source color. Succeeds only when the homogeneous
// division is valid, the source index is in bounds and the source pixel is sky.
bool resolveEnvironmentHole(int2 coords, int2 warpedTexSize, int2 texSize, out float3 color)
{
    color = float3(0.0);
    if (pc.skyAware == 0u)
        return false;

    const float nx = (2.0 * (float(coords.x) + 0.5)) / float(warpedTexSize.x) - 1.0;
    const float ny = 1.0 - (2.0 * (float(coords.y) + 0.5)) / float(warpedTexSize.y);
    float4 ndc = mul(u_Warp.backward, float4(nx, ny, 1.0, 1.0));
    if (abs(ndc.w) < 1e-8)
        return false;
    ndc /= ndc.w;

    const int2 sourceCoord = int2(int(((ndc.x + 1.0) * 0.5) * float(texSize.x)),
                                  int(((1.0 - ndc.y) * 0.5) * float(texSize.y)));
    if (sourceCoord.x < 0 || sourceCoord.x >= texSize.x || sourceCoord.y < 0 || sourceCoord.y >= texSize.y)
        return false;
    // Sky is the source depth 1. The depth is tested, not the geometry identifier, because a
    // time-warp source has no identifier buffer.
    if (t_Depth.Load(int3(sourceCoord, 0)).r < 1.0)
        return false;

    color = t_Color.Load(int3(sourceCoord, 0)).rgb;
    return true;
}

// Geometry identifier a valid target pixel back-projects to; holes report sky.
uint targetGeometryAt(int2 coords, uint payload, int2 warpedTexSize, int2 texSize)
{
    if (isHole(payload))
        return kSkyGeometryId;

    const float nx = (2.0 * (float(coords.x) + 0.5)) / float(warpedTexSize.x) - 1.0;
    const float ny = 1.0 - (2.0 * (float(coords.y) + 0.5)) / float(warpedTexSize.y);
    float4 ndc = mul(u_Warp.backward, float4(nx, ny, decodeDepth01(payload), 1.0));
    ndc /= ndc.w;
    const int2 sourceCoord =
        int2(int(((ndc.x + 1.0) * 0.5) * float(texSize.x)),
             int(((1.0 - ndc.y) * 0.5) * float(texSize.y)));
    return geometryIdAt(sourceCoord, texSize);
}

// Fills g_Tile. Each thread loads its own payload; threads on the group edge also load the
// adjacent border entries. Coordinates are clamped to the image. Ends with a group barrier.
void loadToShared(int2 pix, int2 size, uint2 localId)
{
    const int2 l = int2(localId) + int2(1, 1);

    const uint width = uint(size.x);
    g_Tile[l.y][l.x] =
        payloadLoad(uint(clamp(pix.y, 0, size.y - 1)) * width + uint(clamp(pix.x, 0, size.x - 1)));

    if (localId.x == 0)
        g_Tile[l.y][0] = payloadLoad(uint(clamp(pix.y, 0, size.y - 1)) * width + uint(clamp(pix.x - 1, 0, size.x - 1)));
    if (localId.x == kWorkGroupSizeX - 1)
        g_Tile[l.y][kWorkGroupSizeX + 1] = payloadLoad(uint(clamp(pix.y, 0, size.y - 1)) * width + uint(clamp(pix.x + 1, 0, size.x - 1)));
    if (localId.y == 0)
        g_Tile[0][l.x] = payloadLoad(uint(clamp(pix.y - 1, 0, size.y - 1)) * width + uint(clamp(pix.x, 0, size.x - 1)));
    if (localId.y == kWorkGroupSizeY - 1)
        g_Tile[kWorkGroupSizeY + 1][l.x] = payloadLoad(uint(clamp(pix.y + 1, 0, size.y - 1)) * width + uint(clamp(pix.x, 0, size.x - 1)));

    if (localId.x == 0 && localId.y == 0)
        g_Tile[0][0] = payloadLoad(uint(clamp(pix.y - 1, 0, size.y - 1)) * width + uint(clamp(pix.x - 1, 0, size.x - 1)));
    if (localId.x == kWorkGroupSizeX - 1 && localId.y == 0)
        g_Tile[0][kWorkGroupSizeX + 1] = payloadLoad(uint(clamp(pix.y - 1, 0, size.y - 1)) * width + uint(clamp(pix.x + 1, 0, size.x - 1)));
    if (localId.x == 0 && localId.y == kWorkGroupSizeY - 1)
        g_Tile[kWorkGroupSizeY + 1][0] = payloadLoad(uint(clamp(pix.y + 1, 0, size.y - 1)) * width + uint(clamp(pix.x - 1, 0, size.x - 1)));
    if (localId.x == kWorkGroupSizeX - 1 && localId.y == kWorkGroupSizeY - 1)
        g_Tile[kWorkGroupSizeY + 1][kWorkGroupSizeX + 1] = payloadLoad(uint(clamp(pix.y + 1, 0, size.y - 1)) * width + uint(clamp(pix.x + 1, 0, size.x - 1)));

    GroupMemoryBarrierWithGroupSync();
}

void processPixel(uint3 globalId, uint3 localId)
{
    const int2 pixelCoords = int2(globalId.xy);

    uint colorWidth = 0, colorHeight = 0;
    t_Color.GetDimensions(colorWidth, colorHeight);
    const int2 texSize = int2(colorWidth, colorHeight);

    uint warpedWidth = 0, warpedHeight = 0;
    t_WarpedColor.GetDimensions(warpedWidth, warpedHeight);
    const int2 warpedTexSize = int2(warpedWidth, warpedHeight);

    // Every thread of the group must reach the barrier inside loadToShared, so the bounds check
    // follows the call. Threads outside the image load clamped coordinates.
    loadToShared(pixelCoords, warpedTexSize, localId.xy);

    if (pixelCoords.x >= warpedTexSize.x || pixelCoords.y >= warpedTexSize.y)
        return;

    const uint index = uint(pixelCoords.y * warpedTexSize.x + pixelCoords.x);

    const int2 l = int2(localId.xy) + int2(1, 1);

    uint p = payloadLoad(index);

#if POSTFIX_AA_DEPTH_FIX
    uint neighbors[8] = {
        g_Tile[l.y][l.x - 1],     g_Tile[l.y][l.x + 1],     g_Tile[l.y - 1][l.x],     g_Tile[l.y + 1][l.x],
        g_Tile[l.y - 1][l.x - 1], g_Tile[l.y + 1][l.x + 1], g_Tile[l.y - 1][l.x + 1], g_Tile[l.y + 1][l.x - 1],
    };
#endif

    bool hole = isHole(p);

    // Alg. 3, step 1. With depth filling only sky-guided holes (payload 0xFFFFFFFE) attempt the
    // sky lookup; without it every hole does.
    if (hole && (!ENABLE_DEPTH_SCANLINE_FILL || p == 0xfffffffeu))
    {
        float3 environmentColor;
        if (resolveEnvironmentHole(pixelCoords, warpedTexSize, texSize, environmentColor))
        {
#if USE_DEPTH_AWARE
            colorStore(pixelCoords, float4(environmentColor, 0.5));
#else
            colorStore(pixelCoords, float4(environmentColor, 0.0));
#endif
#if SKY_HOLE_MASK
            t_HoleMask[pixelCoords] = 0.0;
#endif
            return;
        }
    }

    if (hole)
    {
#if ENABLE_DEPTH_SCANLINE_FILL
        if (pc.occlusionAware != 0u && p < 0xfffffffeu)
            p = consistentGuide(pixelCoords, warpedTexSize, texSize, p);
        // A remaining hole stores zero color and its depth guide d unscaled in alpha. This is the
        // level-zero encoding; only coarser pull-push levels use d / 2 + 0.5 for invalid
        // samples. Guides below 0.5 overlap the valid range and are classified as valid by the
        // push step.
#if USE_DEPTH_AWARE
        // Sky-guided holes use -1, which RGBA16F represents exactly and which no depth takes.
        const float alpha = p == 0xfffffffeu ? -1.0 : decodeDepth01(p);
#else
        const float alpha = decodeDepth01(p);
#endif
#else
        const float alpha = 1.0;
#endif
        colorStore(pixelCoords, float4(0.0, 0.0, 0.0, alpha));
        markHole(pixelCoords);
        return;
    }

#if POSTFIX_AA_DEPTH_FIX
    // Outlier correction (Sec. IV-D; Alg. 3, step 3). The four opposing pairs left/right,
    // up/down and the two diagonals are tested for the center depth d. A pair (d1, d2) supports
    // correction when both pixels are valid and inside the image, d1 and d2 satisfy Eq. (1) with
    // t = t_s, and d - max(d1, d2) > t_o (1 - d) + eps (supplementary Eq. 2). The smallest pair
    // mean (d1 + d2) / 2 replaces d for this pixel's back-projection only.
    //
    // The paper tests finite center depths only. A source sky pixel lands in a gap of a
    // magnified near surface in the same way as a pixel of a farther surface does, and sky cannot
    // be seen through a surface, so a center at depth 1 is tested as well; Eq. 2 then reduces to
    // the center lying behind the pair.
    const float centerDepth = decodeDepth01(p);
    const int2 neighborOffsets[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, 1), int2(1, -1), int2(-1, 1),
    };
    float repairedDepth = centerDepth;
    for (int i = 0; i < 4; ++i)
    {
        // At the image border the tile holds clamped copies, which do not oppose each other.
        const int2 coordA = pixelCoords + neighborOffsets[i * 2];
        const int2 coordB = pixelCoords + neighborOffsets[i * 2 + 1];
        if (any(coordA < 0) || any(coordA >= warpedTexSize) ||
            any(coordB < 0) || any(coordB >= warpedTexSize))
            continue;
        const uint pa = neighbors[i * 2];
        const uint pb = neighbors[i * 2 + 1];
        // Holes are excluded even when they carry a depth guide.
        if (isHole(pa) || isHole(pb))
            continue;
        const float a = decodeDepth01(pa);
        const float b = decodeDepth01(pb);
#if VB_WARP
        // Geometry-based variant: both neighbors must back-project to the same non-sky geometry.
        const uint geometryA =
            targetGeometryAt(coordA, pa, warpedTexSize, texSize);
        const uint geometryB =
            targetGeometryAt(coordB, pb, warpedTexSize, texSize);
        if (geometryA == kSkyGeometryId || geometryA != geometryB)
            continue;
#endif
        const bool pairSameSurface = depthViewSameSurface(a, b, pc.depthSimilarityThreshold);
        const float predictedDepth = 0.5 * (a + b);
        // Only a center behind both neighbors is corrected. A center between the pair lies on a
        // slope, and one in front of it may be a thin occluder.
        const bool behindPair = centerDepth > max(a, b);
        const bool centreIsOutlier =
            depthViewSeparated(max(a, b), centerDepth, pc.depthDisparityThreshold4PostFix);
        if (pairSameSurface && behindPair && centreIsOutlier)
        {
            // Normalized depth is affine in screen space on a plane, so the pair mean is the
            // depth of the pair's surface at the center.
            repairedDepth = min(repairedDepth, predictedDepth);
        }
    }
    if (repairedDepth < centerDepth)
        p = min(uint(repairedDepth * kDepth31Max), 0x7FFFFFFFu);
#endif

    const float depth01 = decodeDepth01(p);

    // Alg. 3, step 4: back-project the pixel center. NDC is Y-up: pixel row 0 maps to y = +1.
    const float ndcX      = (2.0 * (float(pixelCoords.x) + 0.5)) / float(warpedTexSize.x) - 1.0;
    const float ndcY     = 1.0 - (2.0 * (float(pixelCoords.y) + 0.5)) / float(warpedTexSize.y);
    const float4 ndcWarped = float4(ndcX, ndcY, depth01, 1.0);

    float4 ndcOriginal = mul(u_Warp.backward, ndcWarped);
    ndcOriginal /= ndcOriginal.w;

    const float2 pixelCoordsOriginalF = float2(((ndcOriginal.x + 1.0) * 0.5) * float(texSize.x),
                                               ((1.0 - ndcOriginal.y) * 0.5) * float(texSize.y));
    // Source point sample index x0: truncation toward zero.
    const int2   pixelCoordsOriginal  = int2(pixelCoordsOriginalF);

    // A valid target pixel whose point sample falls outside the source becomes an ordinary hole.
    if (pixelCoordsOriginal.x < 0 || pixelCoordsOriginal.x >= texSize.x || pixelCoordsOriginal.y < 0 ||
        pixelCoordsOriginal.y >= texSize.y)
    {
        colorStore(pixelCoords, float4(0.0, 0.0, 0.0, 1.0));
        markHole(pixelCoords);
        return;
    }

    // Source visibility. The back-projection also gives the depth at which the point would appear
    // in the source view. A source surface in front of that depth by more than t_c hides the
    // point, so its color is not available in the source image. This happens where depth filling
    // closes a one-pixel disocclusion with the depth of the surface behind it. The pixel becomes a
    // hole that keeps its depth as guide.
    if (pc.occlusionAware != 0u && depth01 < 1.0 &&
        depthViewSeparated(t_Depth.Load(int3(pixelCoordsOriginal, 0)).r, ndcOriginal.z,
                           pc.depthDisparityThreshold4SamplingColor))
    {
        colorStore(pixelCoords, float4(0.0, 0.0, 0.0, ENABLE_DEPTH_SCANLINE_FILL ? depth01 : 1.0));
        markHole(pixelCoords);
        return;
    }

    const float2 uvF = pixelCoordsOriginalF / float2(texSize);

    bool   nearest    = false;
    uint   sampleClass = 0u;
    float4 color       = float4(0.0);

    // Bilinear 2x2 footprint starting at u - 0.5, clamp-to-edge.
    const int2 tapBase = int2(floor(pixelCoordsOriginalF - 0.5));
    const float2 tapFraction = frac(pixelCoordsOriginalF - 0.5);
    const int2 tapOffsets[4] = {int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1)};
    const float tapWeights[4] = {
        (1.0 - tapFraction.x) * (1.0 - tapFraction.y),
        tapFraction.x * (1.0 - tapFraction.y),
        (1.0 - tapFraction.x) * tapFraction.y,
        tapFraction.x * tapFraction.y,
    };
#if VB_WARP
    // Geometry-based variant: keep the samples whose geometry identifier matches the source
    // point sample, or sky for a target depth of 1. The fallbacks match the depth-based path.
    const uint samplingGeometry = depth01 >= 1.0 ? kSkyGeometryId : geometryIdAt(pixelCoordsOriginal, texSize);
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    bool homogeneous = true;
    for (int tap = 0; tap < 4; ++tap)
    {
        const int2 coord = clamp(tapBase + tapOffsets[tap], int2(0, 0), texSize - int2(1, 1));
        const uint geometry = geometryIdAt(coord, texSize);
        if (geometry == samplingGeometry)
        {
            sum += t_Color.Load(int3(coord, 0)).rgb * tapWeights[tap];
            weightSum += tapWeights[tap];
        }
        else
        {
            homogeneous = false;
        }
    }

    if (homogeneous)
    {
        color = t_Color.SampleLevel(s_Linear, uvF, 0);
    }
    else if (weightSum > 1e-4)
    {
        color = float4(sum / weightSum, 1.0);
        nearest = true;
        sampleClass = 1u;
    }
    else
    {
        if (depth01 >= 1.0)
        {
            colorStore(pixelCoords, float4(0.0, 0.0, 0.0,
                USE_DEPTH_AWARE && ENABLE_DEPTH_SCANLINE_FILL ? -1.0 : 1.0));
            markHole(pixelCoords);
            return;
        }
        color = t_Color.Load(int3(pixelCoordsOriginal, 0));
        nearest = true;
        sampleClass = 2u;
    }
#else
    // Color filtering (Sec. IV-C; Alg. 3, steps 6-7). Each bilinear sample is compared with the
    // depth of the source point sample, or with 1 for sky, using Eq. (1) with t = t_c. If all
    // four agree the hardware bilinear result is used. Otherwise the accepted weights are
    // renormalized when their sum exceeds 1e-4. Below that a finite depth falls back to the
    // point sample and a sky pixel becomes a sky-guided hole.
    const float anchorDepth = depth01 >= 1.0 ? 1.0 : t_Depth.Load(int3(pixelCoordsOriginal, 0)).r;
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    bool homogeneous = true;
    for (int tap = 0; tap < 4; ++tap)
    {
        const int2 coord = clamp(tapBase + tapOffsets[tap], int2(0, 0), texSize - int2(1, 1));
        const float depth = t_Depth.Load(int3(coord, 0)).r;
        const bool sameSurface =
            depthViewSameSurface(depth, anchorDepth, pc.depthDisparityThreshold4SamplingColor);
        if (sameSurface)
        {
            sum += t_Color.Load(int3(coord, 0)).rgb * tapWeights[tap];
            weightSum += tapWeights[tap];
        }
        else
            homogeneous = false;
    }
    if (homogeneous)
        color = t_Color.SampleLevel(s_Linear, uvF, 0);
    else if (weightSum > 1e-4)
    {
        color = float4(sum / weightSum, 1.0);
        nearest = true;
        sampleClass = 1u;
    }
    else
    {
        if (depth01 >= 1.0)
        {
            colorStore(pixelCoords, float4(0.0, 0.0, 0.0,
                USE_DEPTH_AWARE && ENABLE_DEPTH_SCANLINE_FILL ? -1.0 : 1.0));
            markHole(pixelCoords);
            return;
        }
        color = t_Color.Load(int3(pixelCoordsOriginal, 0));
        nearest = true;
        sampleClass = 2u;
    }

#endif

    // Point-sampling ablation: overrides the filtered color at finite depths.
    if (pc.pointSampling != 0u && depth01 < 1.0)
    {
        color = t_Color.Load(int3(pixelCoordsOriginal, 0));
        nearest = true;
        sampleClass = 2u;
    }

#if USE_DEPTH_AWARE
    const float alpha = clamp(depth01 * 0.5, 0.0, 0.5);
    colorStore(pixelCoords, float4(color.rgb, alpha));
#else
    colorStore(pixelCoords, float4(color.rgb, 0.0));
#endif

}

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 globalId: SV_DispatchThreadID, uint3 localId: SV_GroupThreadID)
{
    processPixel(globalId, localId);
}
