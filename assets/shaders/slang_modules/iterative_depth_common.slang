// Shared declarations of the iterative depth warping baseline (iterative_bounds_init,
// iterative_bounds_reduce, iterative_depth_search).
module iterative_depth_common;

// Push constants of the three stages. The motion-bounds pyramid is stored level after level in
// one buffer; each level halves the previous one, rounding up.
public struct IterativeConstants
{
    public int2 sourceSize;
    public int2 targetSize;
    public int2 inputSize;     // reduce step: finer level
    public int2 outputSize;    // reduce step: coarser level
    public uint inputOffset;
    public uint outputOffset;
    public uint levels;        // number of pyramid levels
    public uint lastOffset;    // offset of the 1x1 level
    public uint seeds;         // searches per target pixel
    public uint iterations;    // maximum updates per search
    public float convergence;  // accepted residual in target pixels
    public uint pad;
};

public struct IterativeWarpBlock
{
    public float4x4 forward;
    public float4x4 backward;
};

// Motion bounds are axis-aligned boxes (min.xy, max.xy).
public bool validBounds(float4 b) { return all(b.xy <= b.zw); }
public float4 emptyBounds() { return float4(1e30, 1e30, -1e30, -1e30); }
public float4 unionBounds(float4 a, float4 b)
{
    return float4(min(a.xy, b.xy), max(a.zw, b.zw));
}

// Motion of a source pixel under the forward projection F, as (target - source).xy in
// source-pixel units, and its target depth in z. The target position is expressed in the
// source's pixel grid, also when the two resolutions differ. The sky is warped as a surface on
// the far plane and keeps depth 1. A point with w <= 1e-8 has no target position and returns
// depth 2, which callers reject.
public float3 projectedMotion(float4x4 F, int2 pixel, float depth, int2 size)
{
    const float2 uv = (float2(pixel) + 0.5) / float2(size);
    float4 p = mul(F, float4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, min(depth, 1.0), 1.0));
    if (p.w <= 1e-8)
        return float3(0, 0, 2);
    p /= p.w;
    const float2 targetUV = float2(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y));
    return float3((targetUV - uv) * float2(size), depth >= 1.0 ? 1.0 : p.z);
}
