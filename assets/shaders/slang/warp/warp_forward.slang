// Forward depth projection (Sec. IV-A, supplementary Alg. 1).
//
// Each source pixel is projected into the target view through F = M_B * M_A^-1 and its depth is
// written to the payload buffer with an atomic minimum (Eq. 1), which keeps the nearest surface
// per target pixel. No color is written; the backward pass reconstructs it.
//
// Payload (Eq. 2): bit 31 is the hole flag, bits 0-30 hold the normalized depth, 0 at the near
// plane and 0x7FFFFFFF at the far plane. The buffer is cleared to 0xFFFFFFFF before this pass
// (Alg. 1, step 1), so any valid payload compares smaller than a hole.
import vsh;

[VshKeyword("ATOMIC_PLAIN_STORE", "bool", "permute", "global")]
[VshKeyword("WRITE_COUNT", "bool", "permute", "global")]
void __vsh_meta() {}

// ATOMIC_PLAIN_STORE replaces the atomic minimum with a direct store. Visibility is then not
// resolved correctly; the variant is the timing reference of supplementary Sec. 5 (Table 4).
#ifndef ATOMIC_PLAIN_STORE
#define ATOMIC_PLAIN_STORE 0
#endif

// WRITE_COUNT also counts the payload updates issued to each target pixel, for the write-count
// captures of supplementary Sec. 5. Debug view only; the count buffer is cleared to 0 per frame.
#ifndef WRITE_COUNT
#define WRITE_COUNT 0
#endif

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;
static const uint kDepth31Max = 0x7FFFFFFFu;

struct WarpBlock
{
    float4x4 forward;
    float4x4 backward;
};
[[vk::binding(0, 0)]] ConstantBuffer<WarpBlock> u_Warp;

[[vk::binding(0, 1)]] Texture2D t_Depth;
[[vk::binding(1, 1)]] RWStructuredBuffer<uint> s_Payload;
#if WRITE_COUNT
[[vk::binding(2, 1)]] RWStructuredBuffer<uint> s_WriteCount;
#endif

struct PushConstants
{
    int2 warpedTexSize;
    // 0: one target pixel per source pixel (the method of the paper).
    // 1: fixed 2x2 footprint, the 2x2 depth splatting baseline (supplementary Sec. 4).
    int  splatKernel;
    int  pad0;
};
[[vk::push_constant]] PushConstants pc;

// Encodes a normalized depth as a valid payload: clamp to [0, 1], round to 31 bits, hole flag
// cleared (Alg. 1, step 5).
uint packDepthPayload(float depth01)
{
    depth01 = clamp(depth01, 0.0, 1.0);
    return min(uint(round(depth01 * float(kDepth31Max))), kDepth31Max);
}

bool inBounds(int2 p, int2 size)
{
    return p.x >= 0 && p.x < size.x && p.y >= 0 && p.y < size.y;
}

void writePayload(int2 pixelCoords, uint packedDepth)
{
    const uint flatIndex = uint(pixelCoords.y) * uint(pc.warpedTexSize.x) + uint(pixelCoords.x);
#if ATOMIC_PLAIN_STORE
    s_Payload[flatIndex] = packedDepth;
#else
    InterlockedMin(s_Payload[flatIndex], packedDepth);
#endif
#if WRITE_COUNT
    InterlockedAdd(s_WriteCount[flatIndex], 1u);
#endif
}

// Alg. 1, steps 3-6 for one source sample given in NDC.
void warpAndStore(float4x4 warpMatrix, float4 ndcOriginal)
{
    float4 ndcWarped = mul(warpMatrix, ndcOriginal);

    // The homogeneous division is accepted when |w| >= 1e-8.
    if (abs(ndcWarped.w) < 1e-8)
        return;

    ndcWarped /= ndcWarped.w;

    const float2 warpedCoordsContinuous = float2(((ndcWarped.x + 1.0) * 0.5) * float(pc.warpedTexSize.x),
                                                 ((1.0 - ndcWarped.y) * 0.5) * float(pc.warpedTexSize.y));

    const int2 warpedPixelCoords = int2(floor(warpedCoordsContinuous));
    // Source sky (depth 1) is stored as exactly 1 instead of its projected depth. Depth filling
    // identifies sky by the payload 0x7FFFFFFF, so roundoff must not turn it into a finite depth.
    const float warpedDepth01 = ndcOriginal.z >= 1.0 ? 1.0 : ndcWarped.z;
    const uint  packedDepth   = packDepthPayload(warpedDepth01);

    if (pc.splatKernel == 0)
    {
        if (!inBounds(warpedPixelCoords, pc.warpedTexSize))
            return;
        writePayload(warpedPixelCoords, packedDepth);
        return;
    }

    // 2x2 depth splatting baseline: the same payload goes to the floor pixel and its right,
    // lower and lower-right neighbors; overlaps are resolved by the atomic minimum. A fixed
    // footprint in the manner of point splatting (Westover, "Footprint evaluation for volume
    // rendering", 1990; Rusinkiewicz and Levoy, "QSplat", 2000).
    for (int dy = 0; dy <= 1; ++dy)
        for (int dx = 0; dx <= 1; ++dx)
        {
            const int2 coords = warpedPixelCoords + int2(dx, dy);
            if (inBounds(coords, pc.warpedTexSize))
                writePayload(coords, packedDepth);
        }
}

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 globalId: SV_DispatchThreadID)
{
    const int2 pixelCoords = int2(globalId.xy);
    uint       width = 0, height = 0;
    t_Depth.GetDimensions(width, height);
    const int2 texSize = int2(width, height);


    // The dispatch is rounded up to whole work groups. Invocations outside the source image
    // contribute nothing.
    if (!inBounds(pixelCoords, texSize))
        return;

    // Pixel center to NDC. NDC is Y-up: pixel row 0 maps to y = +1.
    const float depth = t_Depth.Load(int3(pixelCoords, 0)).r;
    const float ndcX  = (2.0 * (float(pixelCoords.x) + 0.5)) / float(texSize.x) - 1.0;
    const float ndcY  = 1.0 - (2.0 * (float(pixelCoords.y) + 0.5)) / float(texSize.y);
    const float4 ndcOriginal = float4(ndcX, ndcY, depth, 1.0);

    warpAndStore(u_Warp.forward, ndcOriginal);
}
