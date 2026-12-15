// Iterative depth warping baseline, stage 3 of 3: per-pixel depth search (supplementary Sec. 4).
//
// Fixed-point inversion of the forward mapping after Bowles et al., "Iterative image warping",
// Computer Graphics Forum 31(2), 2012, with the bounded search of Lee, Kim, Eisemann,
// "Iterative depth warping", ACM Transactions on Graphics 37(5), 2018. Neither publication comes
// with source code; motionBound, the bound tightening and the search follow the pseudocode of
// Lee et al. (their Figs. 5 and 4). This variant uses one source depth layer and axis-aligned
// search bounds, and it differs from that pseudocode in one point: a pixel at depth 1 is the sky
// here, which is part of the image, so it is searched as a surface on the far plane instead of
// ending the search.
//
// For a target pixel p the source position q with q + motion(q) = p is searched from several
// seeds inside the motion bound. The nearest converged depth is written as a valid payload;
// pixels without a converged search stay holes (0xFFFFFFFF). The payload has the layout of the
// forward pass, so scanline depth filling and the backward pass follow unchanged. Motion and
// depth are point-sampled. Positions and motion are in source-pixel units.
import vsh;
import iterative_depth_common;

[[vk::binding(0, 0)]] ConstantBuffer<IterativeWarpBlock> u_Warp;
[[vk::binding(0, 1)]] Texture2D<float> t_Depth;
[[vk::binding(1, 1)]] StructuredBuffer<float4> s_Bounds;
[[vk::binding(2, 1)]] RWStructuredBuffer<uint> s_Payload;
[[vk::push_constant]] IterativeConstants pc;

// Union of the motion bounds over a source rectangle (min.xy, max.xy), read from the pyramid.
float4 motionBound(float4 box)
{
    // At level ceil(log2(side)) the entries at the four corners cover the rectangle.
    const float side = max(1.0, max(box.z - box.x, box.w - box.y));
    const uint level = min(uint(ceil(log2(side))), pc.levels - 1);
    int2 size = pc.sourceSize;
    uint offset = 0;
    for (uint l = 0; l < level; ++l)
    {
        offset += size.x * size.y;
        size = (size + 1) / 2;
    }
    const float scale = float(1u << level);
    float4 b = emptyBounds();
    for (int i = 0; i < 4; ++i)
    {
        const float2 p = float2((i & 1) ? box.z : box.x, (i & 2) ? box.w : box.y);
        const int2 c = clamp(int2(floor(p / scale)), int2(0), size - 1);
        b = unionBounds(b, s_Bounds[offset + c.y * size.x + c.x]);
    }
    return b;
}

// 32-bit integer hash for the seed jitter.
uint hashBits(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    const int2 pixel = int2(tid.xy);
    if (any(pixel >= pc.targetSize)) return;
    const uint index = pixel.y * pc.targetSize.x + pixel.x;
    s_Payload[index] = 0xFFFFFFFFu;
    const float2 p = (float2(pixel) + 0.5) * float2(pc.sourceSize) / float2(pc.targetSize);
    // Start from the bound of the whole image (the 1x1 level) and tighten it three times: the
    // sources that can reach p lie in p - bound, and the motion bound of that rectangle replaces
    // the current one. A rectangle without valid motion keeps the bound before it.
    float4 bound = s_Bounds[pc.lastOffset];
    if (!validBounds(bound)) return;
    for (uint step = 0; step < 3; ++step)
    {
        const float4 tighter = motionBound(float4(p - bound.zw, p - bound.xy));
        if (!validBounds(tighter)) break;
        bound = tighter;
    }
    const float2 range = bound.zw - bound.xy;
    // Stratified seeds over the bound: an nx x ny grid with one jittered seed per stratum. A
    // bound that varies along one axis only places all seeds along that axis.
    const bool horizontal = range.y <= 0.5;
    const bool vertical = !horizontal && range.x <= 0.5;
    const uint nx = horizontal ? pc.seeds : (vertical ? 1u : min(8u, pc.seeds));
    const uint ny = (pc.seeds + nx - 1u) / nx;
    float bestDepth = 1.0;
    bool converged = false;
    for (uint seed = 0; seed < pc.seeds; ++seed)
    {
        const uint bits = hashBits(index ^ (seed * 0x9e3779b9u));
        const float2 jitter = float2(bits & 65535u, bits >> 16) / 65536.0;
        const float2 f = (float2(seed % nx, seed / nx) + jitter) / float2(nx, ny);
        float2 q = p - lerp(bound.xy, bound.zw, f);
        // Fixed-point iteration q <- p - motion(q). It stops when q leaves the source or the
        // update is shorter than pc.convergence target pixels.
        for (uint k = 0; k < pc.iterations; ++k)
        {
            if (any(q < 0) || any(q >= float2(pc.sourceSize))) break;
            const int2 samplePixel = int2(floor(q));
            const float3 s = projectedMotion(u_Warp.forward, samplePixel,
                t_Depth.Load(int3(samplePixel, 0)), pc.sourceSize);
            if (s.z < 0 || s.z > 1 || !all(isfinite(s))) break;
            const float2 next = p - s.xy;
            const float error = length((next - q) * float2(pc.targetSize) / float2(pc.sourceSize));
            if (error < pc.convergence)
            {
                bestDepth = min(bestDepth, s.z);
                converged = true;
                break;
            }
            q = next;
        }
    }
    if (converged)
        // float(0x7FFFFFFF) rounds up to 2^31, so depth 1 needs the clamp to stay clear of the hole bit.
        s_Payload[index] = min(uint(round(saturate(bestDepth) * float(0x7FFFFFFFu))), 0x7FFFFFFFu);
}
